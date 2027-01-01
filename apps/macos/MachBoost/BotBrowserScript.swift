import WebKit

/// The code that reads and works a page for a bot.
///
/// It runs in a content world of its own, so a page can neither see it nor replace the
/// functions it uses. A form can still hide its own properties behind fields named after
/// them, so those are always reached through the prototype.
enum BotBrowserScript {
    /// Kept for good, because WebKit drops a world and all it remembers when nobody holds it.
    @MainActor static let world = WKContentWorld.world(name: "machboost-bot")

    /// Called with `command` and `input`; returns a JSON-compatible object.
    static let source = library + "\nreturn await commands[command](input);"

    private static let library = #"""
    const state = globalThis.__machboost ??= {
      refs: new WeakMap(), nodes: new Map(), next: 1, cut: null, changes: 0
    };
    if (!state.observer && document.documentElement) {
      state.observer = new MutationObserver(() => { state.changes += 1; });
      state.observer.observe(document, { childList: true, subtree: true, characterData: true });
    }

    const NAME_LIMIT = 160, TEXT_LIMIT = 600, NODE_LIMIT = 60000, ELEMENT_LIMIT = 400;
    const SKIPPED = new Set(["SCRIPT", "STYLE", "NOSCRIPT", "TEMPLATE", "HEAD", "SVG", "CANVAS", "VIDEO", "AUDIO", "OBJECT", "EMBED"]);
    const INTERACTIVE_ROLES = new Set(["button", "link", "checkbox", "radio", "switch", "tab", "menuitem", "menuitemcheckbox", "menuitemradio", "option", "combobox", "textbox", "searchbox"]);
    const FIELD_ROLES = {
      text: "text field", search: "search field", email: "email field", tel: "phone field", url: "address field",
      number: "number field", date: "date field", time: "time field", month: "month field", week: "week field",
      "datetime-local": "date and time field", color: "color field", range: "slider", password: "password field"
    };
    const PAYMENT = /\b(cvv|cvc|csc|card (number|no|num|holder|expiry|exp)|cardnumber|cc (num|number|exp|csc|name|type)|(credit|debit) card|security code|iban|routing number|account number|sort code)\b/;
    const PRIVATE = /\b(pass ?(word|code|phrase)|passwd|pwd|pin( code| number)?|otp|one time|(verification|authentication|auth|login|sms|access|2fa|mfa) code|2fa|mfa|totp|secret|security (question|answer)|recovery (code|key|phrase)|seed phrase|private key|api key|access token|maiden name|social security|ssn|passport( number| no)?|national id|tax id)\b/;
    const PRIVATE_AUTOCOMPLETE = /\b(current-password|new-password|one-time-code|cc-[a-z-]+)\b/;

    const clean = (text, limit) => {
      const value = String(text ?? "").replace(/\s+/g, " ").trim();
      return value.length > limit ? value.slice(0, limit - 1) + "…" : value;
    };
    const attribute = (node, name) => Element.prototype.getAttribute.call(node, name) ?? "";
    const descendants = (node, query) => Element.prototype.querySelectorAll.call(node, query);
    const words = (text) => String(text ?? "")
      .replace(/([a-z])([A-Z])/g, "$1 $2").replace(/[^\p{L}\p{N}]+/gu, " ").toLowerCase();

    function isVisible(node) {
      if (!node.isConnected) return false;
      const view = node.ownerDocument.defaultView;
      if (!view) return false;
      const style = view.getComputedStyle(node);
      // It has no box of its own, only that of what it holds. WebKit calls that not visible.
      if (style.display === "contents") return !node.parentElement || isVisible(node.parentElement);
      if (node.checkVisibility && !node.checkVisibility({ opacityProperty: true, visibilityProperty: true })) return false;
      if (style.visibility !== "visible" || Number(style.opacity) === 0) return false;
      if (Number.parseFloat(style.fontSize) < 2) return false;
      const box = node.getBoundingClientRect();
      if (box.width <= 1 || box.height <= 1) return style.overflow === "visible" && node.childNodes.length > 0 && box.width + box.height > 0;
      return box.right > -view.scrollX - 1;
    }

    const tag = (node) => node.tagName.toUpperCase();
    const inputType = (node) => (attribute(node, "type") || "text").toLowerCase();
    const isEditable = (node) => node.isContentEditable && !node.parentElement?.isContentEditable;
    /// What a label says, without the contents of a field inside it.
    function labelText(node) {
      if (node.nodeType === Node.TEXT_NODE) return node.data;
      if (["SELECT", "TEXTAREA", "BUTTON", "SCRIPT", "STYLE"].includes(node.tagName)) return "";
      return [...node.childNodes].map(labelText).join(" ");
    }
    const labelOf = (node) => [...(node.labels ?? [])].map(labelText).join(" ");

    const REDRAWN = "a[href], button, summary, input, select, textarea, [role], [contenteditable]";

    function kindOf(node) {
      const name = tag(node), role = attribute(node, "role").toLowerCase();
      if (name === "INPUT") {
        const type = inputType(node);
        if (type === "hidden") return null;
        if (["submit", "button", "image", "reset"].includes(type)) return "button";
        if (["checkbox", "radio"].includes(type)) return "checkbox";
        return type === "file" ? "file" : "field";
      }
      if (name === "TEXTAREA" || isEditable(node)) return "field";
      if (name === "SELECT") return "select";
      if (name === "BUTTON" || name === "SUMMARY") return "button";
      if (name === "A" && node.hasAttribute("href")) return linkTarget(node) ? "link" : "button";
      return INTERACTIVE_ROLES.has(role) ? "button" : null;
    }

    /// The address of a link that only leads somewhere. Anything else is an action.
    function linkTarget(node) {
      const href = attribute(node, "href").trim();
      if (!href || href.startsWith("#") || node.hasAttribute("download")) return "";
      try {
        const url = new URL(href, node.baseURI);
        return ["http:", "https:"].includes(url.protocol) && !url.username && !url.password ? url.href : "";
      } catch { return ""; }
    }

    function looksClickable(node) {
      if (node.childElementCount > 6) return false;
      const view = node.ownerDocument.defaultView;
      const parent = node.parentElement;
      return view.getComputedStyle(node).cursor === "pointer"
        && !(parent && view.getComputedStyle(parent).cursor === "pointer")
        && clean(node.innerText, NAME_LIMIT) !== "";
    }

    const hintsOf = (node) => words([
      attribute(node, "name"), attribute(node, "id"), attribute(node, "placeholder"),
      attribute(node, "aria-label"), attribute(node, "title"), labelOf(node)
    ].join(" "));

    function isCardField(node) {
      return ["INPUT", "SELECT"].includes(tag(node)) && inputType(node) !== "hidden"
        && (/\bcc-/.test(attribute(node, "autocomplete")) || PAYMENT.test(hintsOf(node)));
    }

    function isProtected(node) {
      const kind = kindOf(node);
      if (kind === "button") {
        // Pressing a button beside card details pays with them.
        const form = node.form ?? node.closest("form");
        return form ? [...descendants(form, "input, select")].some(isCardField) : false;
      }
      if (kind !== "field" && kind !== "select") return false;
      if (inputType(node) === "password" && tag(node) === "INPUT") return true;
      if (PRIVATE_AUTOCOMPLETE.test(attribute(node, "autocomplete")) || isCardField(node)) return true;
      if (PRIVATE.test(hintsOf(node))) return true;
      // One-time codes are often split into boxes for a single character.
      const box = node.form ?? node.parentElement?.parentElement;
      return attribute(node, "maxlength") === "1" && !!box
        && descendants(box, 'input[maxlength="1"]').length >= 4;
    }

    function sendsTo(node) {
      const form = node.form;
      if (!form) return "";
      const action = attribute(node, "formaction") || attribute(form, "action");
      try {
        const host = new URL(action || node.baseURI, node.baseURI).host;
        return host === node.ownerDocument.location.host ? "" : host;
      } catch { return ""; }
    }

    function describe(node) {
      const kind = kindOf(node) ?? "button", name = tag(node);
      const shown = clean(node.innerText, NAME_LIMIT);
      let role, title;
      if (kind === "field" || kind === "select" || kind === "file" || kind === "checkbox") {
        const type = inputType(node);
        role = kind === "select" ? "menu" : kind === "file" ? "file field"
          : kind === "checkbox" ? (type === "radio" ? "radio button" : "checkbox")
          : name === "INPUT" ? FIELD_ROLES[type] ?? "text field" : "text area";
        const labelled = attribute(node, "aria-labelledby").split(/\s+/).filter(Boolean)
          .map((id) => node.getRootNode().getElementById?.(id)?.innerText ?? "").join(" ");
        title = [labelOf(node), labelled, attribute(node, "aria-label"), attribute(node, "placeholder"),
          attribute(node, "title"), attribute(node, "name")].map((text) => clean(text, NAME_LIMIT)).find(Boolean);
      } else {
        role = kind === "link" ? "link" : attribute(node, "role").toLowerCase() === "tab" ? "tab" : "button";
        const image = descendants(node, "img[alt], svg title")[0];
        // What a person sees comes first: a hidden label could claim something else.
        title = [shown, name === "INPUT" ? node.value : "", attribute(node, "aria-label"), attribute(node, "title"),
          image ? attribute(image, "alt") || image.textContent : "", attribute(node, "alt")]
          .map((text) => clean(text, NAME_LIMIT)).find(Boolean);
      }
      const result = { role, name: title ?? "", kind, protected: isProtected(node), sends_to: sendsTo(node) };
      if (kind === "link") result.href = linkTarget(node);
      return result;
    }

    function details(node, item) {
      if (item.protected) return item.kind === "button" ? " (pays: only your owner can press it)" : " (private: only your owner can use it)";
      const notes = [];
      if (item.kind === "checkbox") notes.push(node.checked ? "on" : "off");
      if (item.kind === "field") {
        const value = clean(node.value ?? node.innerText, 200);
        notes.push(value ? `now “${value}”` : "empty");
      }
      if (item.kind === "select") {
        const options = [...node.options].map((option) => clean(option.text, 60));
        notes.push(`now “${clean(node.selectedOptions[0]?.text, 60)}”`);
        notes.push(`choices: ${options.slice(0, 30).join(" / ")}${options.length > 30 ? " / …" : ""}`);
      }
      if (node.required && item.kind !== "checkbox") notes.push("required");
      if (node.disabled || attribute(node, "aria-disabled") === "true") notes.push("disabled");
      if (attribute(node, "aria-expanded") === "true") notes.push("open");
      if (item.kind === "link") {
        const url = new URL(item.href);
        if (url.host !== location.host) notes.push(`goes to ${url.host}`);
      }
      if (item.sends_to && item.kind !== "link") notes.push(`sends to ${item.sends_to}`);
      return notes.length ? ` (${notes.join("; ")})` : "";
    }

    function reference(node) {
      let ref = state.refs.get(node);
      if (!ref) {
        ref = state.next++;
        state.refs.set(node, ref);
        state.nodes.set(ref, new WeakRef(node));
      }
      return ref;
    }

    function scroller() {
      const root = document.scrollingElement ?? document.documentElement;
      if (root.scrollHeight > innerHeight + 4) return root;
      let best = null, size = 0;
      for (const node of document.querySelectorAll("main, div, section, article, ul")) {
        if (node.scrollHeight <= node.clientHeight + 4 || node.clientHeight < 100) continue;
        const area = node.clientWidth * node.clientHeight;
        if (area > size && ["auto", "scroll"].includes(getComputedStyle(node).overflowY)) { best = node; size = area; }
      }
      return best ?? root;
    }

    function snapshot({ limit }) {
      const lines = [], elements = {};
      let line = "", used = 0, visited = 0, above = false, cut = null, count = 0;
      const flush = () => {
        const text = line.trim();
        if (text) { lines.push(text); used += text.length + 1; }
        line = "";
      };
      const add = (text) => { line += (line && !line.endsWith(" ") ? " " : "") + text; };
      const isFull = () => used + line.length >= limit || count >= ELEMENT_LIMIT || visited > NODE_LIMIT;

      function walk(node, offset) {
        if (cut !== null) return;
        visited += 1;
        if (node.nodeType === Node.TEXT_NODE) {
          const text = clean(node.data, TEXT_LIMIT);
          if (text) add(text);
          return;
        }
        if (node.nodeType !== Node.ELEMENT_NODE) {
          for (const child of node.childNodes) walk(child, offset);
          return;
        }
        const name = tag(node);
        if (SKIPPED.has(name) || attribute(node, "aria-hidden") === "true") return;
        const view = node.ownerDocument.defaultView;
        let target = node;
        if (name === "LABEL" && node.control && node.control !== node) {
          const control = node.control;
          if (!isVisible(control) && kindOf(control) === "checkbox" && isVisible(node)) target = control;
          else if (!node.contains(control) && isVisible(control)) return;
        }
        if (!isVisible(node)) return;
        const box = node.getBoundingClientRect();
        if (box.height > 0 && box.bottom + offset < 0) { above = true; return; }
        if (isFull()) { cut = Math.max(0, box.top + offset); return; }

        const isControl = kindOf(target) !== null;
        if (isControl || looksClickable(node)) {
          const item = describe(target), ref = reference(target);
          elements[ref] = item;
          count += 1;
          add(`[${ref}] ${item.role} “${item.name}”${details(target, item)}`);
          if (view.getComputedStyle(node).display !== "inline") flush();
          return;
        }
        if (name === "IFRAME") {
          flush();
          let inner = null;
          try { inner = node.contentDocument; } catch {}
          if (inner?.body) {
            walk(inner.body, offset + box.top);
          } else if (box.width > 40 && box.height > 20) {
            let host = "another site";
            try { host = new URL(node.src, node.baseURI).host || host; } catch {}
            add(`(content from ${host} that you cannot read or use)`);
          }
          flush();
          return;
        }
        if (name === "IMG") {
          const text = clean(attribute(node, "alt"), 120);
          if (text) add(`(image: ${text})`);
          return;
        }
        if (name === "BR" || name === "HR") { flush(); return; }
        const isBlock = !["inline", "contents"].includes(view.getComputedStyle(node).display);
        const isCell = name === "TD" || name === "TH";
        if (isBlock && !isCell) flush();
        if (/^H[1-6]$/.test(name)) add("#".repeat(Number(name[1])));
        if (name === "LI") add("-");
        if (isCell && line) add("|");
        const children = node.shadowRoot ? node.shadowRoot.childNodes
          : name === "SLOT" && node.assignedNodes().length ? node.assignedNodes() : node.childNodes;
        for (const child of children) walk(child, offset);
        if (isBlock && !isCell) flush();
      }

      if (document.body) walk(document.body, 0);
      flush();
      const area = scroller();
      const isMore = cut !== null || area.scrollTop + area.clientHeight < area.scrollHeight - 4;
      state.cut = cut;
      if (cut !== null) lines.push("(The page continues. Scroll down for more.)");
      // Many sites hide a part, such as a price, until it has been scrolled to.
      else if (isMore) lines.push("(You are not at the bottom yet. Some of the page may show only after you scroll down.)");
      if (above || area.scrollTop > 4) lines.unshift("(Part of the page is above. Scroll up to see it.)");
      return { text: lines.join("\n"), elements, more: isMore, next: state.next, title: document.title };
    }

    /// Finds what a bot saw, and makes sure it still is what the bot, or its owner, agreed to.
    function find(ref, expect) {
      const stale = "This part of the page has changed since you last read it. Nothing was done yet. The page was read again: find it there and use its new number.";
      if (location.host !== expect.site) return { problem: stale };
      const isAsAgreed = (node) => {
        const item = describe(node);
        return item.role === expect.role && item.name === expect.name && item.sends_to === expect.sends_to;
      };
      let node = state.nodes.get(ref)?.deref();
      if (!node?.isConnected || !isAsAgreed(node)) {
        // Many sites draw a part of the page again all the time. The same thing in its new
        // place will do, as long as there is no doubt which one it is.
        const same = expect.name ? [...document.querySelectorAll(REDRAWN)].filter((other) => kindOf(other) && isVisible(other) && isAsAgreed(other)) : [];
        // Two links to one address, such as in a menu and in the text, are no doubt either.
        const isOnePlace = same.length > 0 && same.every((other) => kindOf(other) === "link" && linkTarget(other) === linkTarget(same[0]));
        if (same.length !== 1 && !isOnePlace) return { problem: stale };
        node = same[0];
      }
      const item = describe(node);
      if (item.protected) return { problem: "That is for your owner only. Nothing was done." };
      if (node.disabled || attribute(node, "aria-disabled") === "true") return { problem: `${item.role} “${item.name}” is disabled. Nothing was done.` };
      const surface = isVisible(node) ? node : [...(node.labels ?? [])].find(isVisible);
      if (!surface) return { problem: `${item.role} “${item.name}” is hidden. Nothing was done.` };
      return { node, item, surface };
    }

    function click(node, surface) {
      surface.scrollIntoView({ block: "center", inline: "nearest", behavior: "instant" });
      const view = node.ownerDocument.defaultView, box = surface.getBoundingClientRect();
      const place = {
        bubbles: true, cancelable: true, composed: true, view, detail: 1, button: 0,
        clientX: box.left + box.width / 2, clientY: box.top + box.height / 2
      };
      node.dispatchEvent(new view.PointerEvent("pointerdown", { ...place, pointerId: 1, isPrimary: true, buttons: 1 }));
      node.dispatchEvent(new view.MouseEvent("mousedown", { ...place, buttons: 1 }));
      if (node.focus) node.focus({ preventScroll: true });
      node.dispatchEvent(new view.PointerEvent("pointerup", { ...place, pointerId: 1, isPrimary: true }));
      node.dispatchEvent(new view.MouseEvent("mouseup", place));
      view.HTMLElement.prototype.click.call(node);
    }

    /// Returns why a value was not accepted, or nothing.
    function setValue(node, item, text, surface) {
      const view = node.ownerDocument.defaultView;
      const changed = () => {
        node.dispatchEvent(new view.InputEvent("input", { bubbles: true, composed: true, inputType: "insertText", data: text }));
        node.dispatchEvent(new view.Event("change", { bubbles: true }));
      };
      if (item.kind === "checkbox") {
        const isOn = /^(on|true|yes|1|checked|selected)$/i.test(text.trim());
        if (!isOn && !/^(off|false|no|0|unchecked)$/i.test(text.trim())) return "give on or off";
        if (node.checked !== isOn) click(node, surface);
        return node.checked === isOn ? "" : "it did not change";
      }
      if (item.kind === "select") {
        const wanted = clean(text, 200).toLowerCase(), options = [...node.options];
        const option = options.find((option) => clean(option.text, 200).toLowerCase() === wanted)
          ?? options.find((option) => option.value.toLowerCase() === wanted);
        if (!option || option.disabled) return "it has no such choice";
        node.selectedIndex = option.index;
        changed();
        return node.selectedIndex === option.index ? "" : "it did not change";
      }
      node.focus({ preventScroll: true });
      if (node.isContentEditable) {
        node.ownerDocument.getSelection().selectAllChildren(node);
        node.ownerDocument.execCommand("insertText", false, text);
        return clean(node.innerText, 5000) === clean(text, 5000) ? "" : "the page changed the text";
      }
      if (node.readOnly) return "it cannot be edited";
      if (node.maxLength >= 0 && text.length > node.maxLength) return `it takes at most ${node.maxLength} characters`;
      const prototype = tag(node) === "TEXTAREA" ? view.HTMLTextAreaElement.prototype : view.HTMLInputElement.prototype;
      Object.getOwnPropertyDescriptor(prototype, "value").set.call(node, text);
      if (node.value !== text && node.value.replace(/\r?\n/g, "\n") !== text) return `it does not accept “${clean(text, 60)}”`;
      changed();
      return "";
    }

    function submit(node) {
      const view = node.ownerDocument.defaultView, form = node.form;
      if (form && [...descendants(form, "input, select")].some(isCardField)) return "This form takes card details, so only your owner can send it.";
      const press = (type) => node.dispatchEvent(new view.KeyboardEvent(type, {
        key: "Enter", code: "Enter", keyCode: 13, which: 13, bubbles: true, cancelable: true, composed: true
      }));
      const isHandled = !press("keydown") | !press("keypress");
      press("keyup");
      if (isHandled || !form || !form.isConnected) return "";
      const invalid = [...descendants(form, "input, select, textarea")].find((field) => field.willValidate && !field.validity.valid);
      if (invalid && !form.hasAttribute("novalidate")) {
        return `The form was not sent: “${describe(invalid).name}” needs attention. ${invalid.validationMessage}`;
      }
      const button = [...descendants(form, 'button, input[type="submit"], input[type="image"]')]
        .find((candidate) => tag(candidate) === "INPUT" || (attribute(candidate, "type") || "submit").toLowerCase() === "submit");
      view.HTMLFormElement.prototype.requestSubmit.call(form, ...(button && !button.disabled ? [button] : []));
      return "";
    }

    const commands = {
      snapshot: (input) => { state.next = Math.max(state.next, input.next); return snapshot(input); },
      status: () => ({ changes: state.changes, ready: document.readyState !== "loading" }),
      click: ({ ref, expect }) => {
        const found = find(ref, expect);
        if (found.problem) return found;
        click(found.node, found.surface);
        return {};
      },
      fill: ({ fields, submit: isSubmitted }) => {
        // Everything is checked first, so a form is never left half filled.
        const found = fields.map((field) => ({ ...find(field.ref, field.expect), text: field.text }));
        const failed = found.find((item) => item.problem);
        if (failed) return { problem: failed.problem };
        const refused = [];
        for (const { node, item, surface, text } of found) {
          const problem = setValue(node, item, text, surface);
          if (problem) refused.push(`“${item.name}”: ${problem}`);
        }
        if (refused.length) return { problem: `Not everything was filled in, and nothing was sent. ${refused.join("; ")}.` };
        const problem = isSubmitted ? submit(found.at(-1).node) : "";
        return problem ? { problem } : {};
      },
      scroll: ({ direction }) => {
        const area = scroller(), before = area.scrollTop, page = Math.max(200, area.clientHeight * 0.9);
        const step = direction === "up" ? -page : state.cut !== null && state.cut > 80 ? state.cut - 40 : page;
        area.scrollBy({ top: step, behavior: "instant" });
        return { moved: Math.abs(area.scrollTop - before) > 1 };
      }
    };
    """#
}
