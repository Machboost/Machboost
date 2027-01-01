import XCTest

final class MachBoostUITests: XCTestCase {
    @MainActor
    func testChatModelPickerHasDedicatedOnlineTab() {
        let app = launchApp()
        let picker = app.buttons["chat-model-picker"]
        XCTAssertTrue(picker.waitForExistence(timeout: 15))
        picker.click()
        let online = app.buttons["Online"]
        XCTAssertTrue(online.waitForExistence(timeout: 5))
        online.click()
        XCTAssertTrue(app.staticTexts["No online models"].waitForExistence(timeout: 5))
        XCTAssertFalse(app.staticTexts["Local & connected models"].exists)
    }

    @MainActor
    func testModelsLibraryHasDedicatedOnlineTab() {
        let app = launchApp()
        XCTAssertTrue(app.staticTexts["Models"].waitForExistence(timeout: 10))
        app.staticTexts["Models"].click()
        let online = app.buttons["Online"]
        XCTAssertTrue(online.waitForExistence(timeout: 5))
        XCTAssertTrue(online.waitForHittable(timeout: 5))
        online.click()
        // A click that lands while the page is still settling can be dropped on slow runners.
        if !app.staticTexts["No online models"].waitForExistence(timeout: 3) {
            online.click()
        }
        XCTAssertTrue(app.staticTexts["No online models"].waitForExistence(timeout: 5))
        XCTAssertFalse(app.staticTexts["Catalog"].exists)
    }

    @MainActor
    func testPrimaryWorkspaceAndNavigationAreReachable() {
        let app = launchApp()
        XCTAssertTrue(app.buttons["new-chat"].waitForExistence(timeout: 10))

        if app.buttons["Continue"].exists {
            app.buttons["Continue"].click()
        }

        XCTAssertTrue(app.buttons["Chats"].exists)
        XCTAssertTrue(app.buttons["Bots"].exists)
        XCTAssertTrue(app.staticTexts["Connections"].exists)
        XCTAssertTrue(app.staticTexts["Models"].exists)
        XCTAssertTrue(app.staticTexts["Server"].exists)
        XCTAssertTrue(app.staticTexts["Settings"].exists)
        XCTAssertFalse(app.buttons["reasoning-effort-selector"].exists)
        XCTAssertLessThan(
            app.buttons["Chats"].frame.minY,
            app.staticTexts["Apps"].frame.minY
        )
    }

    @MainActor
    func testAppsViewOffersVerifiedCodexAndPreviewClaudeControls() {
        let app = launchApp()
        let appsItem = app.staticTexts["Apps"]

        XCTAssertTrue(appsItem.waitForExistence(timeout: 10))
        appsItem.click()

        XCTAssertTrue(app.staticTexts["ChatGPT (Codex)"].waitForExistence(timeout: 3))
        XCTAssertTrue(app.staticTexts["Claude Desktop"].waitForExistence(timeout: 3))
        XCTAssertTrue(app.staticTexts["Codex CLI"].exists)
        XCTAssertTrue(app.staticTexts["Claude Code"].exists)
        XCTAssertTrue(app.buttons["launch-opencode"].exists)
        XCTAssertTrue(app.buttons["launch-copilot"].exists)
        XCTAssertTrue(
            app.descendants(matching: .any)["chatgpt-desktop-toggle"].exists
        )
        XCTAssertTrue(
            app.descendants(matching: .any)["claude-desktop-toggle"].exists
        )
        XCTAssertTrue(
            app.descendants(matching: .any)["apps-host-picker"].exists
        )
        XCTAssertTrue(app.staticTexts["Inference host"].exists)
        XCTAssertTrue(app.staticTexts["Verified"].exists)
        XCTAssertTrue(app.staticTexts["Preview"].exists)
    }

    @MainActor
    func testConnectionsExposeSimpleDeviceFlow() {
        let app = launchApp()
        let connections = app.staticTexts["Connections"]
        XCTAssertTrue(connections.waitForExistence(timeout: 10))
        connections.click()

        XCTAssertTrue(app.staticTexts["Your inference network"].waitForExistence(timeout: 3))
        XCTAssertTrue(app.staticTexts["This Mac"].exists)
        XCTAssertTrue(app.staticTexts["Available devices"].exists)
        XCTAssertTrue(app.staticTexts["Inference pool"].exists)
        let connect = app.buttons["Connect device"]
        XCTAssertTrue(connect.exists)
        connect.click()
        XCTAssertTrue(app.sheets.staticTexts["Connect a device"].waitForExistence(timeout: 3))
        XCTAssertTrue(app.sheets.textFields["192.168.1.20:11435"].exists)
        XCTAssertTrue(app.sheets.secureTextFields["API key from the host"].exists)
        XCTAssertFalse(app.sheets.buttons["Connect"].isEnabled)
        XCTAssertFalse(app.radioButtons["Host pool"].exists)
    }

    @MainActor
    func testRepositoryPickerExposesWorkspaceActions() {
        let app = launchApp()
        let repository = app.descendants(matching: .any)["repository-picker"]

        XCTAssertTrue(repository.waitForExistence(timeout: 20))
        focus(repository)

        XCTAssertTrue(app.menuItems["No Repository"].waitForExistence(timeout: 3))
        XCTAssertTrue(app.menuItems["Open Repository..."].exists)
    }

    @MainActor
    func testServerDeveloperSurfaceOpens() {
        let app = launchApp()
        XCTAssertTrue(app.staticTexts["Server"].waitForExistence(timeout: 10))
        app.staticTexts["Server"].click()
        let developerTab = app.buttons["Developer"]
        XCTAssertTrue(developerTab.waitForExistence(timeout: 3))
        developerTab.click()
        XCTAssertTrue(
            app.descendants(matching: .any)["developer-endpoint-section"]
                .waitForExistence(timeout: 3)
        )
        let localEndpoint = app.staticTexts["Local endpoint"]
        if localEndpoint.waitForExistence(timeout: 1) {
            XCTAssertTrue(
                app.staticTexts["127.0.0.1 is reachable only from this Mac."].exists
            )
            XCTAssertTrue(app.buttons["Enable authenticated LAN access"].exists)
        } else {
            XCTAssertTrue(app.staticTexts["LAN endpoint"].waitForExistence(timeout: 2))
            XCTAssertTrue(
                app.staticTexts["Other devices on this network can connect at this address with the API token."]
                    .exists
            )
            XCTAssertTrue(app.buttons["Disable LAN access"].exists)
        }
        XCTAssertTrue(app.staticTexts["OpenAI Responses"].exists)
        XCTAssertTrue(app.staticTexts["Anthropic Messages"].exists)
        XCTAssertTrue(app.staticTexts["P50 latency"].exists)
        XCTAssertTrue(app.staticTexts["240 ms"].waitForExistence(timeout: 3))
        XCTAssertTrue(app.staticTexts["P95 latency"].exists)
        XCTAssertTrue(app.staticTexts["380 ms"].exists)
    }

    @MainActor
    func testServerCanLoadAndWarmAResidentModel() {
        let app = launchApp()
        XCTAssertTrue(app.staticTexts["Server"].waitForExistence(timeout: 10))
        app.staticTexts["Server"].click()
        let developerTab = app.buttons["Developer"]
        XCTAssertTrue(developerTab.waitForExistence(timeout: 3))
        developerTab.click()

        let load = app.buttons["load-resident-model"]
        XCTAssertTrue(load.waitForExistence(timeout: 3))
        // The button can start below the fold at a small remembered window size.
        let page = app.scrollViews.containing(.button, identifier: "load-resident-model").firstMatch
        for _ in 0..<10 where !load.isHittable {
            page.scroll(byDeltaX: 0, deltaY: -150)
        }
        load.click()

        XCTAssertTrue(app.staticTexts["Resident model ready"].waitForExistence(timeout: 3))
    }

    @MainActor
    func testTeamGatewayAndTraceControlsOpen() {
        let app = launchApp()
        XCTAssertTrue(app.staticTexts["Server"].waitForExistence(timeout: 10))
        app.staticTexts["Server"].click()

        let teamTab = app.buttons["Team"]
        XCTAssertTrue(teamTab.waitForExistence(timeout: 3))
        teamTab.click()
        XCTAssertTrue(
            app.descendants(matching: .any)["team-key-section"]
                .waitForExistence(timeout: 3)
        )
        XCTAssertTrue(app.staticTexts["Create employee key"].waitForExistence(timeout: 3))
        XCTAssertTrue(app.textFields["Name"].exists)
        XCTAssertTrue(app.staticTexts["Coding fleet readiness"].exists)
        XCTAssertTrue(app.staticTexts["Team environment"].exists)

        let logsTab = app.buttons["Logs & evals"]
        XCTAssertTrue(logsTab.exists)
        logsTab.click()
        XCTAssertTrue(app.staticTexts["Trace policy"].exists)
        XCTAssertTrue(app.staticTexts["Request traces"].exists)
        XCTAssertTrue(app.buttons["Save policy"].exists)
    }

    @MainActor
    func testChatStreamsResponseAndPerformanceStatistics() {
        let app = launchApp()
        let composer = app.textFields["Message MachBoost"]
        XCTAssertTrue(composer.waitForExistence(timeout: 10))

        focus(composer)
        composer.typeText("Hello from native UI automation")
        app.buttons["Send message"].click()

        XCTAssertTrue(app.staticTexts["Fixture response."].waitForExistence(timeout: 8))
        XCTAssertTrue(app.staticTexts["20.0 tok/s"].exists)
        // TTFT is measured at client receipt, so it varies with runner timing.
        let ttft = app.descendants(matching: .any)["message-ttft"]
        XCTAssertTrue(ttft.waitForExistence(timeout: 3))
        let value = ttft.label
        XCTAssertTrue(value.hasPrefix("Time to first output: "), ttft.debugDescription)
        XCTAssertTrue(value.hasSuffix(" seconds"), ttft.debugDescription)
        let seconds = Double(value
            .replacingOccurrences(of: "Time to first output: ", with: "")
            .replacingOccurrences(of: " seconds", with: ""))
        XCTAssertNotNil(seconds)
        XCTAssertGreaterThanOrEqual(seconds ?? -1, 0)
    }

    @MainActor
    func testManualSummaryWorksAfterOneExchangeAndIsUsedOnFollowup() {
        let app = launchApp()
        send("Remember release code 73", in: app)
        XCTAssertTrue(app.staticTexts["Fixture response."].waitForExistence(timeout: 10))
        let controls = app.buttons["Generation controls"].firstMatch
        focus(controls)
        let usage = app.descendants(matching: .any)["context-usage"]
        XCTAssertTrue(usage.waitForExistence(timeout: 3))
        XCTAssertTrue("\(usage.label) \(usage.value ?? "")".contains("tokens"))
        let summarize = app.buttons["summarize-context"]
        XCTAssertTrue(summarize.isEnabled)
        summarize.click()
        controls.click()
        XCTAssertTrue(app.buttons["context-summary"].waitForExistence(timeout: 12))
        send("Recall the release code", in: app)
        XCTAssertTrue(app.staticTexts["Summary recall: 73."].waitForExistence(timeout: 10))
    }

    @MainActor
    func testAutomaticSummaryRunsAtThreshold() {
        let app = launchApp(environment: ["MACHBOOST_UI_TEST_SMALL_CONTEXT": "1"])
        let controls = app.buttons["Generation controls"].firstMatch
        XCTAssertTrue(controls.waitForExistence(timeout: 10))
        focus(controls)
        let automatic = app.descendants(matching: .any)["automatic-summary"]
        XCTAssertTrue(automatic.waitForExistence(timeout: 3))
        if automatic.value as? String != "1" && automatic.value as? Int != 1 {
            automatic.click()
        }
        controls.click()
        send("Fill context", in: app)
        XCTAssertTrue(app.buttons["context-summary"].waitForExistence(timeout: 18))
    }

    @MainActor
    func testMuseChatShowsReasoningControlsAndToolCalls() {
        let app = launchApp(environment: [
            "MACHBOOST_UI_TEST_MODEL": "muse-glimmer:30b"
        ])
        let effort = app.buttons["reasoning-effort-selector"]
        XCTAssertTrue(effort.waitForExistence(timeout: 10))
        XCTAssertEqual(effort.value as? String, "Low")
        focus(effort)
        XCTAssertTrue(app.sliders["reasoning-effort-slider"].waitForExistence(timeout: 3))
        XCTAssertTrue(app.buttons["Low reasoning"].exists)
        XCTAssertFalse(app.buttons["Off reasoning"].exists)
        app.buttons["High reasoning"].click()
        XCTAssertTrue(app.buttons["High reasoning"].exists)
        app.buttons["Reset reasoning effort"].click()
        XCTAssertTrue(app.buttons["Reset reasoning effort"].exists)
        effort.click()
        let controls = app.buttons["Generation controls"].firstMatch
        focus(controls)
        XCTAssertTrue(app.staticTexts["Context window"].waitForExistence(timeout: 3))
        XCTAssertFalse(app.sliders["reasoning-effort-slider"].exists)
        controls.click()

        send("Use Muse tools", in: app)

        let reasoning = app.descendants(matching: .any)["message-reasoning"]
        let tool = app.descendants(matching: .any)["tool-call-search_repository"]
        let response = app.staticTexts["Fixture response."]
        XCTAssertTrue(reasoning.waitForExistence(timeout: 8))
        XCTAssertTrue(tool.waitForExistence(timeout: 3))
        XCTAssertTrue(response.waitForExistence(timeout: 3))
        XCTAssertLessThan(reasoning.frame.maxY, tool.frame.minY)
        XCTAssertLessThan(tool.frame.maxY, response.frame.minY)
    }

    @MainActor
    func testConnectedToolCanBeSearchedAndCalledWithStringifiedArguments() {
        let app = launchApp(environment: ["MACHBOOST_UI_TEST_MCP": "1"])
        let tools = app.buttons["chat-tools"]
        XCTAssertTrue(tools.waitForExistence(timeout: 10))
        if (tools.value as? String)?.contains("Connectors") != true {
            tools.click()
            let connectors = toggle("chat-tool-Connected tools", in: app)
            XCTAssertTrue(connectors.waitForExistence(timeout: 3))
            connectors.click()
            tools.click()
        }

        send("Use connected MCP tool", in: app)

        XCTAssertTrue(
            app.descendants(matching: .any)["tool-call-search_mcp_tools"]
                .waitForExistence(timeout: 8)
        )
        XCTAssertTrue(
            app.descendants(matching: .any)["tool-call-call_mcp_tool"]
                .waitForExistence(timeout: 5)
        )
        let approval = app.sheets.buttons["Allow Once"]
        XCTAssertTrue(approval.waitForExistence(timeout: 5))
        approval.click()

        XCTAssertTrue(
            app.staticTexts["MCP tool result: connected."]
                .waitForExistence(timeout: 10)
        )
    }

    @MainActor
    func testCodingAgentShowsMultiRoundActivityAndReviewableChanges() {
        let app = launchApp(environment: [
            "MACHBOOST_UI_TEST_MODEL": "muse-glimmer:30b",
            "MACHBOOST_UI_TEST_CODING": "1",
            "MACHBOOST_UI_TEST_PERMISSION_MODE": "manual",
        ])
        let repository = app.descendants(matching: .any)["repository-picker"]
        XCTAssertTrue(repository.waitForExistence(timeout: 10))
        focus(repository)
        let fixture = app.menuItems["MachBoost fixture"]
        XCTAssertTrue(fixture.waitForExistence(timeout: 3))
        fixture.click()
        let permissionMode = app.descendants(matching: .any)["coding-permission-mode"]
        XCTAssertTrue(permissionMode.waitForExistence(timeout: 3))
        XCTAssertEqual(permissionMode.value as? String, "Manual")
        let developerMode = app.buttons["Developer mode"]
        XCTAssertTrue(developerMode.exists)
        XCTAssertEqual(developerMode.value as? String, "On")
        XCTAssertEqual(developerMode.frame.height, permissionMode.frame.height, accuracy: 2)
        XCTAssertEqual(developerMode.frame.midY, permissionMode.frame.midY, accuracy: 2)
        XCTAssertLessThanOrEqual(developerMode.frame.maxX, permissionMode.frame.minX)
        let changesToggle = app.buttons["workspace-changes-toggle"].firstMatch
        let generationControls = app.buttons["Generation controls"].firstMatch
        XCTAssertTrue(changesToggle.exists)
        XCTAssertGreaterThan(changesToggle.frame.minX, generationControls.frame.maxX)

        send("Exercise coding agent", in: app)

        XCTAssertTrue(
            app.descendants(matching: .any)["tool-call-list_files"]
                .waitForExistence(timeout: 15)
        )
        XCTAssertTrue(
            app.descendants(matching: .any)["tool-call-read_file"]
                .waitForExistence(timeout: 10)
        )
        let approval = app.sheets.buttons["Apply Change"]
        XCTAssertTrue(approval.waitForExistence(timeout: 10))
        approval.click()

        XCTAssertTrue(app.buttons["Send message"].waitForExistence(timeout: 30))
        let finalResponse = app.staticTexts[
            "Reviewed the repository after three tool results."
        ]
        if !finalResponse.exists {
            let transcript = app.scrollViews.containing(
                .any,
                identifier: "chat-scroll-bottom"
            ).firstMatch
            if transcript.exists {
                transcript.swipeUp()
            }
        }
        XCTAssertTrue(
            finalResponse.waitForExistence(timeout: 5)
        )
        let edit = app.descendants(matching: .any)["tool-call-replace_in_file"]
        if !edit.waitForExistence(timeout: 2) {
            // Several finished steps fold into one line.
            app.buttons["tool-steps"].firstMatch.click()
        }
        XCTAssertTrue(edit.waitForExistence(timeout: 5))
        let changes = app.buttons["code-changes"]
        XCTAssertTrue(changes.waitForExistence(timeout: 3))
        let widthBeforeChanges = app.windows.firstMatch.frame.width
        changes.click()
        XCTAssertTrue(app.buttons["Open File"].waitForExistence(timeout: 3))
        XCTAssertTrue(app.buttons["Reveal"].exists)
        let patch = app.staticTexts["change-patch-edit-1"]
        XCTAssertTrue(patch.waitForExistence(timeout: 3))
        let workspaceChanges = app.buttons["workspace-changes-toggle"].firstMatch
        XCTAssertTrue(workspaceChanges.waitForExistence(timeout: 3))
        workspaceChanges.click()
        XCTAssertTrue(
            app.descendants(matching: .any)["workspace-changes-panel"]
                .waitForExistence(timeout: 5)
        )
        XCTAssertEqual(
            app.windows.firstMatch.frame.width,
            widthBeforeChanges,
            accuracy: 2
        )
        XCTAssertTrue(app.staticTexts["main"].exists)
        XCTAssertTrue(
            app.descendants(matching: .any)["workspace-change-Sources/App.swift"]
                .waitForExistence(timeout: 5)
        )
        XCTAssertFalse(
            app.staticTexts.containing(
                NSPredicate(format: "label CONTAINS %@", "<tool_call")
            ).firstMatch.exists
        )
        let preview = XCTAttachment(screenshot: app.windows.firstMatch.screenshot())
        preview.name = "MachBoost coding workspace preview"
        preview.lifetime = .keepAlways
        add(preview)
    }

    @MainActor
    func testLongMarkdownStreamKeepsItsEndVisible() {
        let app = launchApp()
        send("Show a long Markdown response", in: app)

        let endMarker = app.staticTexts["STREAM END MARKER"]
        XCTAssertTrue(endMarker.waitForExistence(timeout: 8))
        let visible = XCTNSPredicateExpectation(
            predicate: NSPredicate(format: "hittable == true"),
            object: endMarker
        )
        XCTAssertEqual(XCTWaiter.wait(for: [visible], timeout: 3), .completed)

        let transcript = app.scrollViews.containing(
            .any,
            identifier: "chat-scroll-bottom"
        ).firstMatch
        XCTAssertTrue(transcript.exists)
        transcript.swipeDown()
        transcript.swipeDown()
        let heading = app.staticTexts["Repository review"]
        XCTAssertTrue(heading.waitForExistence(timeout: 3))
        XCTAssertFalse(heading.frame.isEmpty)

        transcript.swipeUp()
        transcript.swipeUp()
        XCTAssertTrue(endMarker.waitForExistence(timeout: 3))
        XCTAssertFalse(endMarker.frame.isEmpty)
    }

    @MainActor
    func testChatGenerationCanBeStopped() {
        let app = launchApp()
        let composer = app.textFields["Message MachBoost"]
        XCTAssertTrue(composer.waitForExistence(timeout: 10))

        focus(composer)
        composer.typeText("Stop this fixture response")
        app.buttons["Send message"].click()
        let stop = app.buttons["stop-generation"]
        XCTAssertTrue(stop.waitForExistence(timeout: 2))
        app.activate()
        let stopReady = XCTNSPredicateExpectation(
            predicate: NSPredicate(format: "hittable == true"),
            object: stop
        )
        XCTAssertEqual(XCTWaiter.wait(for: [stopReady], timeout: 5), .completed)
        stop.click()

        XCTAssertTrue(app.staticTexts["Stopped"].waitForExistence(timeout: 5))
        XCTAssertFalse(app.sheets.staticTexts["MachBoost cancelled"].exists)
    }

    @MainActor
    func testModelDownloadRequiresConfirmationAndUpdatesCatalog() {
        let app = launchApp()
        XCTAssertTrue(app.staticTexts["Models"].waitForExistence(timeout: 10))
        app.staticTexts["Models"].firstMatch.click()

        let search = app.searchFields["models-page-search-field"]
        XCTAssertTrue(search.waitForExistence(timeout: 3))
        focus(search)
        search.typeText("Llama 3.2 1B")
        let download = app.buttons["Download Llama 3.2 1B"]
        XCTAssertTrue(download.waitForExistence(timeout: 3))
        download.click()
        let confirmation = app.sheets.buttons["Download"]
        XCTAssertTrue(confirmation.waitForExistence(timeout: 2))
        confirmation.click()
        XCTAssertTrue(
            app.descendants(matching: .any)["model-download-progress"]
                .waitForExistence(timeout: 2)
        )

        // The download button disappears while progress is still active.
        // A load control appears only after the catalog confirms cached weights.
        XCTAssertTrue(
            app.buttons["load-model-llama3.2:1b"].waitForExistence(timeout: 8)
        )
        XCTAssertFalse(download.exists)
    }

    @MainActor
    func testChatModelBrowserSearchesNativeModels() {
        let app = launchApp()
        let picker = app.buttons["chat-model-picker"]
        XCTAssertTrue(picker.waitForExistence(timeout: 10))
        picker.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.8)).click()

        let search = app.searchFields["model-search-field"]
        XCTAssertTrue(search.waitForExistence(timeout: 3))
        XCTAssertTrue(app.staticTexts["Choose a model"].exists)
        focus(search)
        search.typeText("Muse")

        XCTAssertEqual(search.value as? String, "Muse")
        XCTAssertTrue(app.buttons["Muse Glimmer 30B, ready"].waitForExistence(timeout: 3))
        XCTAssertFalse(app.buttons["Qwen2.5 3B, ready"].exists)
    }

    @MainActor
    func testModelsPageSearchDoesNotDuplicateTyping() {
        let app = launchApp()
        let models = app.staticTexts["Models"].firstMatch
        XCTAssertTrue(models.waitForExistence(timeout: 10))
        models.click()

        let search = app.searchFields["models-page-search-field"]
        XCTAssertTrue(search.waitForExistence(timeout: 3))
        focus(search)
        search.typeText("gemma")

        XCTAssertEqual(search.value as? String, "gemma")
    }

    @MainActor
    func testFirstRunRequiresConfirmedModelDownload() {
        let app = launchApp(environment: ["MACHBOOST_UI_TEST_NO_CACHED_MODELS": "1"])
        XCTAssertTrue(app.staticTexts["Choose your first model"].waitForExistence(timeout: 10))
        XCTAssertFalse(app.buttons["Continue"].exists)

        let download = app.buttons["onboarding-download-model"]
        XCTAssertTrue(download.waitForExistence(timeout: 3))
        download.click()
        let confirmation = app.sheets.buttons["Download"]
        XCTAssertTrue(confirmation.waitForExistence(timeout: 2))
        confirmation.click()

        let continueButton = app.buttons["Continue"]
        XCTAssertTrue(continueButton.waitForExistence(timeout: 5))
        continueButton.click()
        XCTAssertTrue(app.buttons["Chats"].waitForExistence(timeout: 3))
    }

    @MainActor
    func testVisionAndTextContextRemainPinnedAcrossPrompts() {
        let app = launchApp(environment: [
            "MACHBOOST_UI_TEST_MODEL": "qwen2.5-vl:3b",
            "MACHBOOST_UI_TEST_ATTACHMENTS": "image,text",
        ])
        XCTAssertTrue(app.staticTexts["fixture-image.png"].waitForExistence(timeout: 10))
        XCTAssertTrue(app.staticTexts["fixture-context.txt"].exists)

        send("Inspect the attached material", in: app)
        let responses = app.staticTexts.matching(
            identifier: "Fixture context: 1 image, 1 file."
        )
        XCTAssertTrue(responses.firstMatch.waitForExistence(timeout: 8))

        send("Now answer a separate follow-up", in: app)
        XCTAssertTrue(responses.element(boundBy: 1).waitForExistence(timeout: 8))
    }

    @MainActor
    func testResponseCanBeRegenerated() {
        let app = launchApp()
        send("Generate this response twice", in: app)
        let response = app.staticTexts["Fixture response."]
        XCTAssertTrue(response.waitForExistence(timeout: 8))

        let regenerate = app.buttons["regenerate-response"]
        XCTAssertTrue(regenerate.waitForExistence(timeout: 2))
        focus(regenerate)
        XCTAssertTrue(
            app.staticTexts["Regenerated fixture response."].waitForExistence(timeout: 8)
        )
    }

    @MainActor
    func testCommandPaletteOpensAChatFromTheKeyboard() {
        let app = launchApp(environment: ["MACHBOOST_UI_TEST_CHATS": "6"])
        XCTAssertTrue(app.staticTexts["sidebar-chat-Dinner ideas 2"].waitForExistence(timeout: 10))
        app.typeKey("k", modifierFlags: .command)
        let search = app.textFields["palette-search"]
        XCTAssertTrue(search.waitForExistence(timeout: 3))
        search.typeText("dinner 2\r")
        XCTAssertTrue(search.waitForNonExistence(timeout: 3))
        XCTAssertTrue(app.descendants(matching: .any)["chat-title"].waitForExistence(timeout: 3))
        // Back returns to the chat before.
        app.typeKey("[", modifierFlags: .command)
        XCTAssertTrue(app.textFields["Message MachBoost"].waitForExistence(timeout: 3))
    }

    @MainActor
    func testSlashOpensCommandsInTheMessageBox() {
        let app = launchApp()
        let composer = app.textFields["Message MachBoost"]
        XCTAssertTrue(composer.waitForExistence(timeout: 10))
        focus(composer)
        composer.typeText("/mod")
        XCTAssertTrue(app.buttons["Change the model"].waitForExistence(timeout: 3))
        composer.typeText("\r")
        XCTAssertTrue(app.staticTexts["Choose a model"].waitForExistence(timeout: 3))
    }

    @MainActor
    func testAChatKeepsWritingWhileAnotherIsOpen() {
        let app = launchApp()
        send("Show a long Markdown response", in: app)
        app.buttons["new-chat"].click()
        XCTAssertTrue(app.staticTexts["What are we working on?"].waitForExistence(timeout: 5))
        XCTAssertFalse(app.buttons["stop-generation"].exists, "The new chat is free to use")
        app.staticTexts["sidebar-chat-Show a long Markdown response"].click()
        XCTAssertTrue(app.staticTexts["STREAM END MARKER"].waitForExistence(timeout: 20))
    }

    @MainActor
    func testConversationHistoryCanBeSearched() {
        let app = launchApp()
        let title = "Quarterly roadmap needle"
        send(title, in: app)
        XCTAssertTrue(app.staticTexts["Fixture response."].waitForExistence(timeout: 8))

        let search = app.textFields["Search chats"]
        XCTAssertTrue(search.waitForExistence(timeout: 3))
        focus(search)
        search.typeText("roadmap needle")
        XCTAssertTrue(app.staticTexts[title].firstMatch.waitForExistence(timeout: 3))
    }

    @MainActor
    func testSettingsExposeLoginAndUpdateControls() {
        let app = launchApp()
        XCTAssertTrue(app.staticTexts["Settings"].waitForExistence(timeout: 10))
        app.staticTexts["Settings"].click()

        let controls = app.descendants(matching: .any)
        XCTAssertTrue(controls["launch-at-login"].waitForExistence(timeout: 3))
        let automaticUpdates = toggle("automatic-updates", in: app)
        XCTAssertTrue(automaticUpdates.waitForExistence(timeout: 5))
        XCTAssertEqual(String(describing: automaticUpdates.value ?? ""), "1")
        XCTAssertTrue(app.buttons["check-for-updates"].exists)
        XCTAssertTrue(
            app.staticTexts[
                "Checks GitHub Releases; community installation is manual"
            ].exists
        )
        XCTAssertTrue(app.staticTexts["Telemetry"].exists)
        XCTAssertTrue(app.staticTexts["Disabled"].exists)
    }

    @MainActor
    func testBotsOfferExamplesAndCreateOneWithoutAccess() {
        let app = launchApp(environment: ["MACHBOOST_UI_TEST_DESTINATION": "bots"])
        XCTAssertTrue(app.staticTexts["Start with an example"].waitForExistence(timeout: 10))
        XCTAssertTrue(
            app.staticTexts["Bots run while MachBoost is open and your Mac is awake"].exists
        )

        app.buttons["Use Morning project brief"].click()
        let save = app.buttons["save-bot"]
        XCTAssertTrue(save.waitForExistence(timeout: 5))
        XCTAssertTrue(app.buttons["example-folder"].exists)
        XCTAssertFalse(save.isEnabled)
        app.buttons["Cancel"].click()

        let practice = app.buttons["Use Daily practice question"]
        XCTAssertTrue(practice.waitForHittable(timeout: 5))
        practice.click()
        XCTAssertTrue(save.waitForExistence(timeout: 5))
        XCTAssertTrue(save.waitForHittable(timeout: 5))
        XCTAssertTrue(save.isEnabled)
        save.click()

        // A new bot opens straight into its conversation.
        XCTAssertTrue(app.staticTexts["Talk to Daily practice question"].waitForExistence(timeout: 5))
        openPanel("About", in: app)
        XCTAssertTrue(app.staticTexts["No file access"].waitForExistence(timeout: 5))
        app.buttons["manage-bots"].click()
        XCTAssertTrue(app.buttons["bot-Daily practice question"].waitForExistence(timeout: 5))
        XCTAssertFalse(app.staticTexts["Start with an example"].exists)
    }

    @MainActor
    func testBotApprovalPauseAndHistory() {
        let app = launchApp(environment: [
            "MACHBOOST_UI_TEST_DESTINATION": "bots",
            "MACHBOOST_UI_TEST_BOTS": "1",
        ])
        let allow = app.buttons["Approve"]
        XCTAssertTrue(allow.waitForExistence(timeout: 10))
        XCTAssertTrue(app.staticTexts["Issue triage wants to use add_comment"].exists)
        XCTAssertTrue(app.staticTexts.containing(
            NSPredicate(format: "value CONTAINS %@", "Which macOS version")
        ).firstMatch.exists)
        allow.click()
        XCTAssertTrue(allow.waitForNonExistence(timeout: 5))

        app.buttons["bots-pause"].click()
        XCTAssertTrue(app.buttons["Resume bots"].waitForExistence(timeout: 5))

        app.buttons["bot-Morning project brief"].click()
        openPanel("Runs", in: app)
        let run = app.buttons["bot-run_brief"]
        XCTAssertTrue(run.waitForExistence(timeout: 5))
        run.click()
        XCTAssertTrue(app.staticTexts["Replied"].waitForExistence(timeout: 5))
        app.buttons["Memory"].click()
        XCTAssertTrue(app.descendants(matching: .any)["Change this memory"].firstMatch.waitForExistence(timeout: 5))
        XCTAssertTrue(app.buttons["bot-memory-forget"].exists)
    }

    @MainActor
    func testWritingToANewBotStartsItWithoutAForm() {
        let app = launchApp()
        XCTAssertTrue(app.buttons["new-chat"].waitForExistence(timeout: 10))
        app.buttons["Bots"].click()
        XCTAssertTrue(app.buttons["start-bot"].waitForExistence(timeout: 5))
        app.buttons["start-bot"].click()

        XCTAssertTrue(app.textFields["new-bot-name"].waitForExistence(timeout: 5))
        let composer = app.textFields["bot-composer"]
        focus(composer)
        composer.typeText("hey\r")

        XCTAssertTrue(app.buttons["sidebar-bot-My bot"].waitForExistence(timeout: 5))
        XCTAssertEqual(app.sheets.count, 0)
        XCTAssertTrue(app.staticTexts["hey"].waitForExistence(timeout: 5))
        XCTAssertTrue(app.staticTexts["Fixture reply to your message."].waitForExistence(timeout: 20))

        // A starter needs no typing at all.
        app.buttons["start-bot"].click()
        let starter = app.buttons["Start Study buddy"]
        XCTAssertTrue(starter.waitForHittable(timeout: 5))
        starter.click()
        XCTAssertTrue(app.staticTexts["Talk to Study buddy"].waitForExistence(timeout: 5))
        XCTAssertTrue(app.buttons["sidebar-bot-Study buddy"].exists)
    }

    @MainActor
    func testSpokenWordsWaitInTheMessageBox() {
        let app = launchApp()
        XCTAssertTrue(app.buttons["Bots"].waitForExistence(timeout: 10))
        app.buttons["Bots"].click()
        let composer = app.textFields["bot-composer"]
        XCTAssertTrue(composer.waitForExistence(timeout: 5))

        app.buttons["voice-button"].click()
        let heard = NSPredicate(format: "value == %@", "Which invoices are overdue?")
        expectation(for: heard, evaluatedWith: composer)
        waitForExpectations(timeout: 5)

        XCTAssertTrue(app.buttons["Talk"].waitForExistence(timeout: 5), "A pause turns the microphone off")
        XCTAssertFalse(app.staticTexts["Which invoices are overdue?"].exists, "Nothing is sent without asking")
    }

    @MainActor
    func testMainBotMakesABotThatCanBeUndone() {
        let app = launchApp()
        XCTAssertTrue(app.buttons["Bots"].waitForExistence(timeout: 10))
        // The tab opens on the main bot, which is made on first use.
        app.buttons["Bots"].click()
        XCTAssertTrue(app.staticTexts["What are we doing today?"].waitForExistence(timeout: 5))
        let composer = app.textFields["bot-composer"]
        focus(composer)
        composer.typeText("Make me a research bot\r")

        XCTAssertTrue(app.descendants(matching: .any)["bot-change"].firstMatch.waitForExistence(timeout: 15))
        XCTAssertTrue(app.buttons["sidebar-bot-Researcher"].waitForExistence(timeout: 5))
        app.buttons["Undo"].click()
        XCTAssertTrue(app.buttons["sidebar-bot-Researcher"].waitForNonExistence(timeout: 5))
        XCTAssertTrue(app.buttons["sidebar-bot-Mach"].exists)
    }

    @MainActor
    func testPagesOpenBesideTheConversation() {
        let app = launchApp(environment: [
            "MACHBOOST_UI_TEST_BOTS": "1",
            "MACHBOOST_UI_TEST_DESTINATION": "bot",
        ])
        let card = app.buttons["bot-page-card"]
        XCTAssertTrue(card.waitForExistence(timeout: 10))
        card.click()
        XCTAssertTrue(app.descendants(matching: .any)["bot-page-menu"].firstMatch.waitForExistence(timeout: 15))
        app.buttons["Close page"].click()
        XCTAssertTrue(app.buttons["Close side panel"].exists)
    }

    @MainActor
    func testChatsAndBotsHaveSeparateListsAndKeepTheirPlace() {
        let app = launchApp(environment: [
            "MACHBOOST_UI_TEST_BOTS": "many",
            "MACHBOOST_UI_TEST_CHATS": "40",
        ])
        let chat = app.staticTexts["sidebar-chat-Dinner ideas 2"]
        let bot = app.buttons["sidebar-bot-Issue triage"]
        XCTAssertTrue(chat.waitForExistence(timeout: 10))
        XCTAssertTrue(app.buttons["Today"].exists)
        XCTAssertFalse(bot.exists)
        chat.click()

        app.buttons["Bots"].click()
        XCTAssertTrue(bot.waitForExistence(timeout: 5))
        XCTAssertFalse(chat.exists)
        XCTAssertFalse(app.buttons["Today"].exists)
        XCTAssertTrue(app.textFields["Search bots"].exists)
        bot.click()
        XCTAssertTrue(app.staticTexts["Issue triage wants to use add_comment"].waitForExistence(timeout: 5))

        app.buttons["Chats"].click()
        XCTAssertTrue(chat.waitForExistence(timeout: 5))
        XCTAssertFalse(app.textFields["bot-composer"].exists)
        app.buttons["Bots"].click()
        XCTAssertTrue(app.staticTexts["Issue triage wants to use add_comment"].waitForExistence(timeout: 5))
    }

    @MainActor
    func testBotRepliesAppearWhileTheyAreWritten() {
        let app = launchApp(environment: ["MACHBOOST_UI_TEST_BOTS": "1"])
        openBot("Weekly TODO sweep", in: app)
        XCTAssertTrue(app.staticTexts["Talk to Weekly TODO sweep"].waitForExistence(timeout: 5))
        let composer = app.textFields["bot-composer"]
        focus(composer)
        composer.typeText("Anything urgent?\r")

        XCTAssertTrue(app.staticTexts["Anything urgent?"].waitForExistence(timeout: 5))
        XCTAssertTrue(app.descendants(matching: .any)["bot-live-text"].firstMatch.waitForExistence(timeout: 5))
        XCTAssertTrue(app.buttons["stop-bot"].exists)
        XCTAssertFalse(app.staticTexts["Fixture reply to your message."].exists)

        XCTAssertTrue(app.staticTexts["Fixture reply to your message."].waitForExistence(timeout: 20))
        XCTAssertTrue(app.buttons["stop-bot"].waitForNonExistence(timeout: 5))
        XCTAssertFalse(app.descendants(matching: .any)["bot-live-text"].firstMatch.exists)
    }

    @MainActor
    func testChatRepliesAppearWhileTheyAreWritten() {
        let app = launchApp()
        send("Stream a long reply", in: app)
        XCTAssertTrue(app.staticTexts.containing(
            NSPredicate(format: "value CONTAINS %@", "of a long reply.")
        ).firstMatch.waitForExistence(timeout: 5))
        XCTAssertTrue(app.buttons["stop-generation"].exists)
    }

    @MainActor
    func testBotConversationShowsTeammatesToolsAndApprovals() {
        let app = launchApp(environment: ["MACHBOOST_UI_TEST_BOTS": "1"])
        openBot("Morning project brief", in: app)
        XCTAssertTrue(app.staticTexts["to Issue triage"].waitForExistence(timeout: 5))
        app.buttons["activity-run_chat"].click()
        XCTAssertTrue(app.buttons.containing(
            NSPredicate(format: "label CONTAINS %@", "Search files for “TODO”")
        ).firstMatch.waitForExistence(timeout: 5))

        app.buttons["sidebar-bot-Issue triage"].click()
        XCTAssertTrue(app.staticTexts["Issue triage wants to use add_comment"].waitForExistence(timeout: 5))
        app.buttons["Deny"].click()
        XCTAssertTrue(app.buttons["Approve"].waitForNonExistence(timeout: 5))
    }

    @MainActor
    func testPageApprovalShowsTheWholeAddressAndWarnsAboutIt() {
        let app = launchApp(environment: [
            "MACHBOOST_UI_TEST_BOTS": "1",
            "MACHBOOST_UI_TEST_DESTINATION": "bot",
            "MACHBOOST_UI_TEST_BOT_STATE": "waiting_approval",
        ])
        XCTAssertTrue(app.staticTexts["Morning project brief wants to read a web page"].waitForExistence(timeout: 10))
        XCTAssertTrue(app.staticTexts.containing(
            NSPredicate(format: "value BEGINSWITH %@ AND value ENDSWITH %@", "https://example.com/?d=", "for%20Q1.")
        ).firstMatch.exists)
        XCTAssertTrue(app.descendants(matching: .any)["address-warning"].firstMatch.exists)
    }

    @MainActor
    func testBrowserIsTurnedOnInPlaceAndHandedOver() {
        let app = launchApp(environment: [
            "MACHBOOST_UI_TEST_BOTS": "1",
            "MACHBOOST_UI_TEST_DESTINATION": "bot",
            "MACHBOOST_UI_TEST_BOT_STATE": "running",
            "MACHBOOST_UI_TEST_BOTS_SCREEN": "browser-bot",
        ])
        let take = app.buttons["Take control"]
        XCTAssertTrue(take.waitForExistence(timeout: 10))
        focus(take)
        let handBack = app.buttons["Hand back"]
        XCTAssertTrue(handBack.waitForExistence(timeout: 5))
        focus(handBack)
        XCTAssertTrue(handBack.waitForNonExistence(timeout: 5))

        let access = app.descendants(matching: .any)["browser-access"].firstMatch
        XCTAssertEqual(String(describing: access.value ?? ""), "1")
        access.click()
        XCTAssertTrue(app.descendants(matching: .any)["browser-risk"].firstMatch.waitForNonExistence(timeout: 5))
        XCTAssertEqual(String(describing: access.value ?? ""), "0")
    }

    @MainActor
    func testBrowserSharesOnlyReviewedText() {
        let app = launchApp(environment: [
            "MACHBOOST_UI_TEST_BOTS": "1",
            "MACHBOOST_UI_TEST_DESTINATION": "bot",
        ])
        let link = app.links["guide to retries"]
        XCTAssertTrue(link.waitForExistence(timeout: 10))
        link.click()
        let share = app.buttons["share-page"]
        XCTAssertTrue(share.waitForExistence(timeout: 5))
        XCTAssertEqual(app.textFields["browser-address"].value as? String, "https://example.com/import-retries")

        share.click()
        let preview = app.sheets.staticTexts["share-preview"]
        XCTAssertTrue(preview.waitForExistence(timeout: 5))
        XCTAssertTrue((preview.value as? String)?.contains("An import that stops halfway") == true)
        let question = app.sheets.textFields["share-question"]
        focus(question)
        question.typeText("Does this fit our case?")
        app.sheets.buttons["send-page"].click()
        XCTAssertTrue(share.waitForExistence(timeout: 5))

        let address = app.textFields["browser-address"]
        address.doubleClick()
        address.typeKey("a", modifierFlags: .command)
        address.typeText("file:///etc/passwd\r")
        XCTAssertTrue(app.staticTexts["Enter a web address, such as example.com."].waitForExistence(timeout: 5))

        // In a small window the browser lies over the conversation.
        app.buttons["Close side panel"].firstMatch.click()
        XCTAssertTrue(app.staticTexts["Does this fit our case?"].waitForExistence(timeout: 5))
    }

    @MainActor
    func testNotificationClickReopensTheWindowOnThatBot() {
        let app = launchApp(environment: [
            "MACHBOOST_UI_TEST_BOTS": "1",
            "MACHBOOST_UI_TEST_NOTIFICATION_CLICK": "1",
        ])
        XCTAssertTrue(app.buttons["new-chat"].waitForExistence(timeout: 10))
        app.typeKey("w", modifierFlags: .command)
        XCTAssertTrue(app.buttons["new-chat"].waitForNonExistence(timeout: 3))

        XCTAssertTrue(app.staticTexts["Issue triage wants to use add_comment"].waitForExistence(timeout: 20))
        XCTAssertTrue(app.textFields["bot-composer"].exists)
    }

    @MainActor
    func testBotEditorExplainsWebRiskAndOffersTeammates() {
        let app = launchApp(environment: [
            "MACHBOOST_UI_TEST_BOTS": "1",
            "MACHBOOST_UI_TEST_DESTINATION": "bots",
            "MACHBOOST_UI_TEST_BOTS_SCREEN": "editor-middle",
        ])
        let web = app.sheets.popUpButtons["bot-web"]
        XCTAssertTrue(web.waitForExistence(timeout: 10))
        XCTAssertTrue(app.sheets.staticTexts["web-risk"].exists)
        web.click()
        app.menuItems["Off"].click()
        XCTAssertTrue(app.sheets.staticTexts["web-risk"].waitForNonExistence(timeout: 5))
        let teammate = app.sheets.checkBoxes["Teammate Issue triage"]
        XCTAssertTrue(teammate.exists)
        let before = String(describing: teammate.value ?? "")
        teammate.click()
        XCTAssertNotEqual(String(describing: teammate.value ?? ""), before)
        XCTAssertTrue(toggle("bot-notify", in: app.sheets.firstMatch).exists)
        app.buttons["save-bot"].click()
        XCTAssertTrue(web.waitForNonExistence(timeout: 5))
    }

    @MainActor
    func testOlderServerKeepsBotsWithoutConversations() {
        let app = launchApp(environment: [
            "MACHBOOST_UI_TEST_BOTS": "legacy",
            "MACHBOOST_UI_TEST_DESTINATION": "bot",
        ])
        XCTAssertTrue(app.buttons["bot-run_brief"].waitForExistence(timeout: 10))
        XCTAssertFalse(app.textFields["bot-composer"].exists)
        // Without conversations there is nothing to write to, so the form still opens.
        app.buttons["start-bot"].click()
        XCTAssertTrue(app.buttons["save-bot"].waitForExistence(timeout: 5))
        app.buttons["Cancel"].click()
        XCTAssertFalse(app.buttons["Browser"].exists)
    }

    @MainActor
    func testConnectorCatalogFillsInTheForm() {
        let app = launchApp(environment: ["MACHBOOST_UI_TEST_DESTINATION": "extensions"])
        let setUp = app.buttons["Set up Sample issues"]
        XCTAssertTrue(setUp.waitForExistence(timeout: 10))
        setUp.click()
        let save = app.sheets.buttons["Save"]
        XCTAssertTrue(save.waitForExistence(timeout: 5))
        XCTAssertFalse(save.isEnabled)
        XCTAssertTrue(app.sheets.textFields.containing(
            NSPredicate(format: "value == %@", "Sample issues")
        ).firstMatch.exists)
        let token = app.sheets.secureTextFields.firstMatch
        XCTAssertTrue(token.exists)
        focus(token)
        token.typeText("example")
        XCTAssertTrue(save.isEnabled)
        app.sheets.buttons["Cancel"].click()
    }

    @MainActor
    func testBotNotificationsCanBeTurnedOnAndOff() {
        let app = launchApp(environment: ["MACHBOOST_UI_TEST_DESTINATION": "settings"])
        let toggle = self.toggle("bot-notifications", in: app)
        XCTAssertTrue(toggle.waitForExistence(timeout: 10))
        XCTAssertEqual(String(describing: toggle.value ?? ""), "0")
        toggle.click()
        XCTAssertEqual(String(describing: toggle.value ?? ""), "1")
        toggle.click()
        XCTAssertEqual(String(describing: toggle.value ?? ""), "0")
    }

    @MainActor
    func testTheAppOpensOnTheMainBot() throws {
        let app = launchApp(environment: ["MACHBOOST_UI_TEST_BOTS": "1", "MACHBOOST_UI_TEST_START": "main-bot"])
        XCTAssertTrue(app.staticTexts["What are we doing today?"].waitForExistence(timeout: 10))
        XCTAssertTrue(app.buttons["Bots"].isSelected)
        app.typeKey("2", modifierFlags: .command)
        XCTAssertTrue(app.buttons["Chats"].isSelected)
        app.typeKey("1", modifierFlags: .command)
        XCTAssertTrue(app.staticTexts["What are we doing today?"].waitForExistence(timeout: 5))
    }

    @MainActor
    private func launchApp(environment: [String: String] = [:]) -> XCUIApplication {
        continueAfterFailure = false
        let app = XCUIApplication()
        app.launchArguments += [
            "-machboost.chat.maxTokens", "0",
            "-machboost.chat.optionalOutputLimitMigrated", "YES",
            "-machboost.chat.temperature", "0.2",
            "-machboost.chat.codingMode", "YES",
            "-machboost.chat.reasoningStrength", "off",
            "-machboost.chat.showReasoning", "YES",
            "-machboost.chat.autoSummarize", "YES",
            "-machboost.chat.summaryThreshold", "90",
            "-machboost.chat.routeMode", "localOnly",
            "-machboost.inference.mode.v1", "local",
            "-machboost.sidebar.workspaceCollapsed", "NO",
            "-machboost.bots.panelShare", "0.46",
        ]
        app.launchEnvironment["MACHBOOST_UI_TESTING"] = "1"
        app.launchEnvironment["MACHBOOST_SOURCE_ROOT"] = repositoryRoot()
        // Whatever the app starts keeps its files here, away from those of the person.
        let home = "/private/tmp/machboost-ui-tests"
        app.launchEnvironment["MACHBOOST_HOME"] = home
        app.launchEnvironment["MACHBOOST_WORKSPACE_HOME"] = home + "/workspaces"
        for (key, value) in environment {
            app.launchEnvironment[key] = value
        }
        // Set TEST_RUNNER_MACHBOOST_UI_TEST_WINDOW to try the size of a smaller screen.
        if let frame = ProcessInfo.processInfo.environment["MACHBOOST_UI_TEST_WINDOW"] {
            app.launchArguments += ["-NSWindow Frame main-AppWindow-1", frame]
        }
        addTeardownBlock {
            if app.state != .notRunning {
                app.terminate()
            }
        }
        app.launch()
        app.activate()
        dismissSystemPrompts()
        return app
    }

    /// Declines whatever macOS asks. Its questions lie over the app and take the clicks.
    @MainActor
    private func dismissSystemPrompts() {
        let prompts = XCUIApplication(bundleIdentifier: "com.apple.UserNotificationCenter").dialogs
        for _ in 0..<3 where prompts.firstMatch.exists {
            let prompt = prompts.firstMatch
            let words = prompt.staticTexts.allElementsBoundByIndex.map { $0.value as? String ?? $0.label }
            let answers = prompt.buttons.allElementsBoundByIndex.map { $0.title.isEmpty ? $0.label : $0.title }
            print("macOS asked: \(words) \(answers)")
            let decline = prompt.buttons.matching(NSPredicate(format: "title BEGINSWITH 'Don' OR label BEGINSWITH 'Don'")).firstMatch
            (decline.exists ? decline : prompt.buttons.firstMatch).click()
        }
    }

    nonisolated private func repositoryRoot() -> String {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .path
    }

    @MainActor
    private func focus(_ element: XCUIElement) {
        element.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5)).click()
    }

    @MainActor
    private func openPanel(_ tab: String, in app: XCUIApplication) {
        let toggle = app.buttons["toggle-panel"]
        XCTAssertTrue(toggle.waitForExistence(timeout: 5))
        if !app.buttons[tab].exists { toggle.click() }
        XCTAssertTrue(app.buttons[tab].waitForExistence(timeout: 5))
        app.buttons[tab].click()
    }

    /// A switch or a checkbox. Which of the two macOS calls it depends on the version.
    @MainActor
    private func toggle(_ identifier: String, in parent: XCUIElement) -> XCUIElement {
        parent.descendants(matching: .any).matching(identifier: identifier).firstMatch
    }

    @MainActor
    private func openBot(_ name: String, in app: XCUIApplication) {
        XCTAssertTrue(app.buttons["Bots"].waitForExistence(timeout: 10))
        app.buttons["Bots"].click()
        let row = app.buttons["sidebar-bot-\(name)"]
        XCTAssertTrue(row.waitForExistence(timeout: 10))
        // In a low window the row can be scrolled out of sight, and a click would then
        // reach whatever lies there instead. Searching brings it to the top.
        let footer = app.staticTexts["Apps"].exists ? app.staticTexts["Apps"] : app.buttons["toggle-workspace"]
        let isCovered = footer.exists && row.frame.maxY > footer.frame.minY
        if isCovered {
            let search = app.textFields["Search bots"]
            focus(search)
            search.typeText(name)
            XCTAssertTrue(row.waitForExistence(timeout: 5))
        }
        row.click()
        if isCovered { app.buttons["Clear search"].click() }
    }

    @MainActor
    private func send(_ message: String, in app: XCUIApplication) {
        let composer = app.textFields["Message MachBoost"]
        XCTAssertTrue(composer.waitForExistence(timeout: 10))
        focus(composer)
        composer.typeText(message)
        app.buttons["Send message"].click()
    }
}

private extension XCUIElement {
    func waitForHittable(timeout: TimeInterval) -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            if exists && isHittable { return true }
            RunLoop.current.run(until: Date().addingTimeInterval(0.1))
        }
        return exists && isHittable
    }
}
