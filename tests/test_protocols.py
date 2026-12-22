from __future__ import annotations

import unittest

from machboost.protocols import (
    anthropic_body,
    anthropic_cache_affinity,
    anthropic_messages,
    anthropic_stop_reason,
    anthropic_thinking_signature,
    claude_code_session_title,
    compact_claude_code_messages,
    compact_claude_code_tools,
    is_claude_code_request,
    responses_messages,
    responses_tools,
    select_anthropic_tools,
)


def tool(name: str, description: str = "") -> dict:
    return {
        "name": name,
        "description": description,
        "input_schema": {"type": "object", "properties": {}},
    }


class ResponsesProtocolTests(unittest.TestCase):
    def test_expands_namespaced_tools_with_qualified_names(self):
        converted = responses_tools(
            [
                {
                    "type": "namespace",
                    "name": "workspace",
                    "tools": [
                        {
                            "type": "function",
                            "name": "read_file",
                            "description": "Read a file",
                            "parameters": {
                                "type": "object",
                                "properties": {"path": {"type": "string"}},
                                "required": ["path"],
                            },
                        }
                    ],
                },
                {
                    "type": "namespace",
                    "name": "mcp__codex_apps__github",
                    "tools": [{"type": "function", "name": "_search"}],
                },
            ]
        )

        self.assertEqual(
            [item["function"]["name"] for item in converted],
            ["workspace.read_file", "mcp__codex_apps__github_search"],
        )
        self.assertEqual(
            converted[0]["function"]["parameters"]["required"],
            ["path"],
        )

    def test_parallel_calls_share_one_turn_and_list_outputs_become_text(self):
        converted = responses_messages(
            {
                "input": [
                    {"type": "function_call", "call_id": "a", "name": "shell", "arguments": "{}"},
                    {"type": "function_call", "call_id": "b", "name": "shell", "arguments": "{}"},
                    {
                        "type": "function_call_output",
                        "call_id": "a",
                        "output": [{"type": "input_text", "text": "first"}],
                    },
                    {"type": "function_call_output", "call_id": "b", "output": "second"},
                ]
            }
        )

        self.assertEqual([call["id"] for call in converted[0]["tool_calls"]], ["a", "b"])
        self.assertEqual([row["content"] for row in converted[1:]], ["first", "second"])

    def test_accepts_codex_control_history_and_custom_tool_calls(self):
        converted = responses_messages(
            {
                "input": [
                    {"type": "reasoning", "id": "rs_1", "encrypted_content": "opaque"},
                    {
                        "type": "custom_tool_call",
                        "call_id": "call_1",
                        "name": "apply_patch",
                        "input": "*** Begin Patch",
                    },
                    {
                        "type": "custom_tool_call_output",
                        "call_id": "call_1",
                        "output": "Done!",
                    },
                    {"type": "compaction_trigger"},
                    {"type": "message", "role": "user", "content": "Continue"},
                ]
            }
        )

        self.assertEqual(len(converted), 3)
        self.assertEqual(
            converted[0]["tool_calls"][0]["function"]["name"],
            "apply_patch",
        )
        self.assertEqual(converted[1]["role"], "tool")
        self.assertEqual(converted[2]["content"], "Continue")


class AnthropicMessageTests(unittest.TestCase):
    def convert(self, *content):
        return anthropic_messages({"messages": [{"role": "user", "content": list(content)}]})

    def test_tool_results_precede_text_sent_with_them(self):
        messages = self.convert(
            {"type": "text", "text": "<system-reminder>note</system-reminder>"},
            {"type": "tool_result", "tool_use_id": "a", "content": "done"},
        )
        self.assertEqual([row["role"] for row in messages], ["tool", "user"])

    def test_failed_tool_results_are_marked_as_errors(self):
        messages = self.convert(
            {"type": "tool_result", "tool_use_id": "a", "is_error": True, "content": "boom"}
        )
        self.assertEqual(messages[0]["content"], "Error: boom")

    def test_images_returned_by_tools_are_kept(self):
        source = {"type": "base64", "media_type": "image/png", "data": "AAAA"}
        messages = self.convert(
            {
                "type": "tool_result",
                "tool_use_id": "a",
                "content": [{"type": "text", "text": "shot"}, {"type": "image", "source": source}],
            }
        )
        self.assertEqual(messages[0]["content"], "shot")
        self.assertTrue(messages[1]["tool_images"])
        self.assertEqual(
            messages[1]["content"][1]["image_url"]["url"], "data:image/png;base64,AAAA"
        )

    def test_text_documents_are_read_and_binary_ones_are_refused(self):
        document = {
            "type": "document",
            "title": "Notes",
            "source": {"type": "text", "media_type": "text/plain", "data": "body"},
        }
        self.assertEqual(self.convert(document)[0]["content"][0]["text"], "Notes\nbody")
        with self.assertRaisesRegex(ValueError, "document source"):
            self.convert({"type": "document", "source": {"type": "base64", "data": ""}})


class AnthropicToolSelectionTests(unittest.TestCase):
    def test_all_tools_are_kept_without_a_limit(self):
        tools = [tool(f"tool_{index}") for index in range(70)]
        self.assertEqual(select_anthropic_tools(tools, [], limit=0), tools)

    def test_keeps_core_and_query_relevant_tools(self):
        tools = [tool(f"unrelated_{index}", "Manage an unrelated resource") for index in range(70)]
        tools.extend(
            [
                tool("mcp__filesystem__read_file", "Read a repository file"),
                tool("get_revenue_report", "Fetch sponsorship revenue reports"),
            ]
        )

        selected = select_anthropic_tools(
            tools,
            [{"role": "user", "content": "Read the repo and inspect the revenue report"}],
            limit=8,
        )

        names = {item["name"] for item in selected}
        self.assertLessEqual(len(selected), 8)
        self.assertIn("mcp__filesystem__read_file", names)
        self.assertIn("get_revenue_report", names)

    def test_keeps_previously_used_and_explicitly_forced_tools(self):
        tools = [tool(f"tool_{index}") for index in range(60)]
        tools.extend([tool("prior_tool"), tool("forced_tool")])
        messages = [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "call_1",
                        "name": "prior_tool",
                        "input": {},
                    }
                ],
            },
            {"role": "user", "content": "Continue"},
        ]

        selected = select_anthropic_tools(
            tools,
            messages,
            tool_choice={"type": "tool", "name": "forced_tool"},
            limit=4,
        )

        names = {item["name"] for item in selected}
        self.assertEqual(len(selected), 4)
        self.assertIn("prior_tool", names)
        self.assertIn("forced_tool", names)

    def test_small_tool_sets_are_unchanged(self):
        tools = [tool("read_file"), tool("write_file")]

        self.assertEqual(select_anthropic_tools(tools, [], limit=48), tools)

    def test_follow_up_queries_keep_the_initial_conversation_tool_prefix(self):
        tools = [tool(f"unrelated_{index}") for index in range(12)]
        tools.extend(
            [
                tool("read_file", "Read repository files"),
                tool("revenue_report", "Fetch revenue data"),
            ]
        )
        initial = [{"role": "user", "content": "Inspect the repository files"}]
        follow_up = [
            *initial,
            {"role": "assistant", "content": "The repository is available."},
            {"role": "user", "content": "Now fetch the revenue report"},
        ]

        initial_names = [
            item["name"] for item in select_anthropic_tools(tools, initial, limit=4)
        ]
        follow_up_names = [
            item["name"] for item in select_anthropic_tools(tools, follow_up, limit=4)
        ]

        self.assertEqual(follow_up_names, initial_names)
        self.assertIn("read_file", initial_names)

    def test_irrelevant_large_tools_do_not_fill_the_cap(self):
        tools = [
            tool("Bash", "Run a command"),
            tool("Read", "Read a file"),
            tool("Edit", "Edit a file"),
            tool("Write", "Write a file"),
            tool("Monitor", "M" * 12_000),
            tool("DesignSync", "D" * 12_000),
        ]

        selected = select_anthropic_tools(
            tools,
            [{"role": "user", "content": "Reply with exactly OK"}],
            limit=12,
        )

        self.assertEqual(
            [item["name"] for item in selected],
            ["Bash", "Read", "Edit", "Write"],
        )


class AnthropicCacheAffinityTests(unittest.TestCase):
    def test_separates_agent_and_utility_requests_in_one_claude_session(self):
        base = {
            "model": "claude-opus-5",
            "metadata": {
                "user_id": '{"device_id":"device-1","session_id":"session-42"}'
            },
            "messages": [{"role": "user", "content": "Inspect this repository"}],
        }

        utility = anthropic_cache_affinity(base, [])
        agent = anthropic_cache_affinity(base, [tool("Read")])

        self.assertNotEqual(agent, utility)
        self.assertEqual(
            agent,
            anthropic_cache_affinity(
                {
                    **base,
                    "messages": [
                        *base["messages"],
                        {"role": "assistant", "content": "I will inspect it."},
                    ],
                },
                [tool("Read")],
            ),
        )

    def test_fallback_affinity_is_stable_across_follow_ups(self):
        initial = {
            "model": "local-model",
            "system": "stable system",
            "messages": [{"role": "user", "content": "Initial request"}],
        }
        follow_up = {
            **initial,
            "messages": [
                *initial["messages"],
                {"role": "assistant", "content": "First answer"},
                {"role": "user", "content": "Continue"},
            ],
        }

        self.assertEqual(
            anthropic_cache_affinity(initial, [tool("Read")]),
            anthropic_cache_affinity(follow_up, [tool("Read")]),
        )


class ClaudeCodeCompactionTests(unittest.TestCase):
    def test_detects_claude_code_from_harness_without_user_agent(self):
        payload = {
            "system": (
                "You are an interactive agent that helps users with software "
                "engineering tasks."
            )
        }

        self.assertTrue(is_claude_code_request(payload, "Python-urllib/3"))
        self.assertTrue(is_claude_code_request({}, "claude-cli/2.1.255"))
        self.assertFalse(
            is_claude_code_request(
                {"system": "You are a concise assistant."},
                "anthropic-sdk-python/1.0",
            )
        )

    def test_compacts_tool_prose_without_changing_schema_contract(self):
        verbose = "Detailed guidance that repeats client behavior. " * 80
        tools = [
            {
                "name": "Read",
                "description": "Reads a file from the local filesystem. " + verbose,
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": verbose,
                        },
                        "mode": {
                            "type": "string",
                            "enum": ["text", "binary"],
                            "description": verbose,
                        },
                    },
                    "required": ["path"],
                    "additionalProperties": False,
                },
            }
        ]

        compacted = compact_claude_code_tools(tools)

        self.assertEqual([item["name"] for item in compacted], ["Read"])
        schema = compacted[0]["input_schema"]
        self.assertEqual(schema["required"], ["path"])
        self.assertEqual(schema["properties"]["mode"]["enum"], ["text", "binary"])
        self.assertFalse(schema["additionalProperties"])
        self.assertNotIn("repeats client behavior", str(compacted))
        self.assertLess(len(str(compacted)), len(str(tools)) // 4)

    def test_extracts_session_title_without_running_the_model(self):
        payload = {
            "system": (
                "You are naming a coding session. "
                'Return JSON with a single "title" field.'
            ),
            "messages": [
                {
                    "role": "user",
                    "content": "<session>Fix the doubled model search input</session>",
                }
            ],
        }

        self.assertEqual(
            claude_code_session_title(payload),
            "Fix doubled model search",
        )

    def test_ignores_normal_anthropic_requests(self):
        self.assertIsNone(
            claude_code_session_title(
                {
                    "system": "You are a coding assistant.",
                    "messages": [{"role": "user", "content": "Fix search"}],
                }
            )
        )

    def test_compacts_harness_boilerplate_and_drops_unavailable_agent_catalog(self):
        messages = [
            {
                "role": "system",
                "content": """
You are an interactive agent that helps users with software engineering tasks.

# Harness
Long generic harness instructions.

# Environment
 - Primary working directory: /tmp/project
 - Is a git repository: true
 - Platform: darwin
 - Shell: zsh

# Corrections
Long correction instructions.
""",
            },
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "Available agent types for the Agent tool:\n- Explore\n\nThe following skills are available for use with the Skill tool:\n- docs",
                    }
                ],
            },
            {"role": "user", "content": "Inspect the repository"},
        ]

        compacted = compact_claude_code_messages(
            messages,
            selected_tool_names={"Bash", "Read", "Edit", "Write"},
        )

        self.assertEqual(len(compacted), 2)
        system = str(compacted[0]["content"])
        self.assertIn("interactive coding agent", system)
        self.assertIn("Primary working directory: /tmp/project", system)
        self.assertIn("never repeat the exact same tool call", system)
        self.assertNotIn("Long correction instructions", system)
        self.assertEqual(compacted[-1], messages[-1])


class AnthropicMessageTests(unittest.TestCase):
    def test_local_thinking_has_a_stable_nonempty_signature(self):
        signature = anthropic_thinking_signature("Inspect the repository.")

        self.assertTrue(signature.startswith("machboost-v1:"))
        self.assertEqual(
            signature,
            anthropic_thinking_signature("Inspect the repository."),
        )
        self.assertNotEqual(signature, anthropic_thinking_signature("Edit the file."))

    def test_response_maps_backend_completion_reasons(self):
        self.assertEqual(
            anthropic_stop_reason("length", has_tool_calls=False),
            "max_tokens",
        )
        self.assertEqual(
            anthropic_stop_reason("stop", has_tool_calls=False),
            "end_turn",
        )
        self.assertEqual(
            anthropic_stop_reason("length", has_tool_calls=True),
            "tool_use",
        )

    def test_nonstreaming_thinking_uses_transport_signature_and_stop_reason(self):
        body = anthropic_body(
            message_id="msg_1",
            model="local-model",
            text="",
            thinking="Inspecting.",
            tool_calls=[],
            usage={"prompt_tokens": 2, "completion_tokens": 3},
            metadata={},
            stop_reason="max_tokens",
        )

        self.assertEqual(body["stop_reason"], "max_tokens")
        self.assertTrue(body["content"][0]["signature"].startswith("machboost-v1:"))

    def test_prior_thinking_is_accepted_without_replaying_private_reasoning(self):
        messages = anthropic_messages(
            {
                "messages": [
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "thinking",
                                "thinking": "I should inspect the repository first.",
                                "signature": "signed-reasoning",
                            },
                            {"type": "text", "text": "I will inspect the repository."},
                            {
                                "type": "tool_use",
                                "id": "tool_1",
                                "name": "list_files",
                                "input": {"path": "."},
                            },
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "tool_1",
                                "content": "README.md\nsrc",
                            }
                        ],
                    },
                ]
            }
        )

        self.assertEqual(messages[0]["content"], [{"type": "text", "text": "I will inspect the repository."}])
        self.assertEqual(messages[0]["tool_calls"][0]["function"]["name"], "list_files")
        self.assertEqual(messages[1]["role"], "tool")
        self.assertNotIn("inspect the repository first", str(messages))

    def test_redacted_thinking_block_is_accepted(self):
        messages = anthropic_messages(
            {
                "messages": [
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "redacted_thinking", "data": "opaque"},
                            {"type": "text", "text": "Done."},
                        ],
                    }
                ]
            }
        )

        self.assertEqual(messages, [{"role": "assistant", "content": [{"type": "text", "text": "Done."}]}])


if __name__ == "__main__":
    unittest.main()
