import AppKit
import MachBoostDaemonClient
import SwiftUI
import UniformTypeIdentifiers

/// A finished picture, wherever it is kept.
struct PictureItem: Identifiable, Equatable {
    let id: String
    let prompt: String
    let width: Int
    let height: Int

    var ratio: CGFloat { CGFloat(max(1, width)) / CGFloat(max(1, height)) }

    var shape: ImageShape { width == height ? .square : width > height ? .wide : .tall }

    var fileName: String {
        let words = prompt.split { !$0.isLetter && !$0.isNumber }.prefix(6).joined(separator: " ")
        return "\(words.isEmpty ? "Picture" : words).png"
    }
}

/// What its owner changed before making a picture again.
struct PictureChange: Equatable {
    var prompt: String
    var shape: ImageShape
    var keepsLook = true
}

/// Where pictures come from: a bot's pictures on the server, or a chat's on this Mac.
@MainActor
protocol PictureSource {
    func data(of item: PictureItem) async throws -> Data
    func remake(_ item: PictureItem, with change: PictureChange) async throws
    func delete(_ item: PictureItem) async throws
}

/// A picture in a conversation, with ways to keep it, change it, and throw it away.
struct PictureCard: View {
    static let maximumWidth: CGFloat = 380
    static let maximumHeight: CGFloat = 420
    private static let corner: CGFloat = 17

    @State private var picture: NSImage?
    @State private var file: Data?
    @State private var problem: String?
    @State private var isHovered = false
    @State private var isOpen = false
    @State private var isChanging = false
    @State private var isConfirmingDelete = false
    let item: PictureItem
    let source: any PictureSource

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Button { isOpen = true } label: { image }
                .buttonStyle(.plain)
                .disabled(picture == nil)
                .accessibilityLabel("Picture: \(item.prompt)")
                .accessibilityHint("Opens it larger")
                .accessibilityIdentifier("picture")
                .overlay(alignment: .bottomTrailing) { controls }
            if let problem { PictureProblem(text: problem) }
        }
        .onHover { isHovered = $0 }
        .contextMenu {
            Button("Copy picture", action: copy)
            Button("Save picture…", action: save)
            Button("Make it again…") { isChanging = true }
            Divider()
            Button("Delete picture…", role: .destructive) { isConfirmingDelete = true }
        }
        .task(id: item.id) { await load() }
        .sheet(isPresented: $isOpen) {
            PicturePreview(item: item, picture: picture, copy: copy, save: save) { isOpen = false }
        }
        .confirmationDialog("Delete this picture?", isPresented: $isConfirmingDelete) {
            Button("Delete picture", role: .destructive) { attempt { try await source.delete(item) } }
        } message: {
            Text("This cannot be undone.")
        }
    }

    private var size: CGSize {
        let width = min(Self.maximumWidth, Self.maximumHeight * item.ratio)
        return CGSize(width: width, height: width / item.ratio)
    }

    private var image: some View {
        ZStack {
            AppStyle.inset
            if let picture {
                Image(nsImage: picture).resizable().scaledToFill()
            } else if problem == nil {
                ProgressView().controlSize(.small)
            } else {
                Image(systemName: "photo.badge.exclamationmark")
                    .font(.system(size: 22, weight: .light))
                    .foregroundStyle(AppStyle.inkFaint)
            }
        }
        .aspectRatio(item.ratio, contentMode: .fit)
        .frame(maxWidth: size.width, maxHeight: size.height)
        .clipShape(RoundedRectangle(cornerRadius: Self.corner, style: .continuous))
        .contentShape(Rectangle())
    }

    private var controls: some View {
        HStack(spacing: 2) {
            control("Copy picture", "doc.on.doc", action: copy)
            control("Save picture", "square.and.arrow.down", action: save)
            control("Make it again with changes", "arrow.clockwise") { isChanging = true }
                .popover(isPresented: $isChanging, arrowEdge: .bottom) {
                    PictureChangeForm(item: item) { change in
                        isChanging = false
                        attempt { try await source.remake(item, with: change) }
                    }
                }
                .accessibilityIdentifier("picture-again")
        }
        .padding(3)
        .background(AppStyle.surface.opacity(0.94), in: Capsule())
        .padding(8)
        // The form belongs to these, so they stay while it is open.
        .modifier(ShownOnHover(isHovered: isHovered || isChanging))
        .disabled(file == nil)
    }

    private func control(_ title: String, _ symbol: String, action: @escaping () -> Void) -> some View {
        Button(action: action) { Image(systemName: symbol).font(.system(size: 11.5, weight: .medium)) }
            .buttonStyle(AppIconButtonStyle())
            .accessibilityLabel(title)
            .help(title)
    }

    private func load() async {
        problem = nil
        do {
            let data = try await source.data(of: item)
            guard let loaded = NSImage(data: data) else { throw CocoaError(.fileReadCorruptFile) }
            file = data
            picture = loaded
        } catch is CancellationError {
        } catch let error as URLError where error.code == .cancelled {
        } catch {
            problem = "This picture could not be opened. \(error.localizedDescription)"
        }
    }

    private func attempt(_ action: @escaping () async throws -> Void) {
        problem = nil
        Task {
            do { try await action() } catch is CancellationError {} catch { problem = error.localizedDescription }
        }
    }

    private func copy() {
        guard let file else { return }
        NSPasteboard.general.clearContents()
        // The file itself, which keeps the note that it was generated.
        NSPasteboard.general.setData(file, forType: .png)
    }

    private func save() {
        guard let file else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.png]
        panel.nameFieldStringValue = item.fileName
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            try file.write(to: url, options: .atomic)
        } catch {
            problem = error.localizedDescription
        }
    }
}

struct PictureProblem: View {
    let text: String

    var body: some View {
        Label(text, systemImage: "exclamationmark.triangle.fill")
            .font(.system(size: 12))
            .foregroundStyle(AppStyle.amber)
            .fixedSize(horizontal: false, vertical: true)
            .accessibilityIdentifier("picture-problem")
    }
}

/// Holds the place of a picture while it is made.
struct PictureProgress: View {
    let width: Int
    let height: Int
    let step: Int
    let steps: Int
    var stop: (() -> Void)?

    var body: some View {
        let ratio = CGFloat(max(1, width)) / CGFloat(max(1, height))
        let shownWidth = min(PictureCard.maximumWidth, PictureCard.maximumHeight * ratio) * 0.72
        VStack(spacing: 12) {
            Image(systemName: "photo")
                .font(.system(size: 24, weight: .light))
                .foregroundStyle(AppStyle.accent)
            ProgressView(value: Double(step), total: Double(max(1, steps)))
                .tint(AppStyle.brand)
                .frame(maxWidth: 150)
            Text(status)
                .font(.system(size: 11.5).monospacedDigit())
                .foregroundStyle(AppStyle.inkMuted)
            if let stop { Button("Stop", action: stop).controlSize(.small).buttonStyle(.appGhost) }
        }
        .frame(maxWidth: shownWidth)
        .frame(height: shownWidth / ratio)
        .background(AppStyle.inset, in: RoundedRectangle(cornerRadius: 17, style: .continuous))
        .accessibilityElement(children: .contain)
        .accessibilityLabel(status)
        .accessibilityIdentifier("picture-progress")
    }

    private var status: String {
        // The first step comes only after the model is ready.
        step == 0 ? "Getting the image model ready" : "Making the picture, step \(step) of \(steps)"
    }
}

/// Changes what a picture shows before it is made again.
private struct PictureChangeForm: View {
    @State private var change: PictureChange
    let make: (PictureChange) -> Void

    init(item: PictureItem, make: @escaping (PictureChange) -> Void) {
        _change = State(initialValue: PictureChange(prompt: item.prompt, shape: item.shape))
        self.make = make
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Make it again")
                .font(.system(size: 13, weight: .semibold))
                .foregroundStyle(AppStyle.ink)
            TextField("What the picture shows", text: $change.prompt, axis: .vertical)
                .lineLimit(3 ... 8)
                .textFieldStyle(AppTextFieldStyle())
                .accessibilityIdentifier("picture-prompt")
            AppSegmentedPicker(
                "Shape",
                selection: $change.shape,
                options: ImageShape.allCases.map { .init(value: $0, title: $0.rawValue.capitalized) }
            )
            Toggle("Stay close to this picture", isOn: $change.keepsLook)
                .font(.system(size: 12))
                .foregroundStyle(AppStyle.ink)
            HStack {
                Spacer()
                Button("Make picture") { make(change) }
                    .buttonStyle(.appPrimary)
                    .disabled(change.prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    .accessibilityIdentifier("picture-make")
            }
        }
        .padding(16)
        .frame(width: 320)
        .background(AppStyle.surface)
    }
}

private struct PicturePreview: View {
    let item: PictureItem
    let picture: NSImage?
    let copy: () -> Void
    let save: () -> Void
    let close: () -> Void

    var body: some View {
        VStack(spacing: 0) {
            if let picture {
                Image(nsImage: picture).resizable().scaledToFit().accessibilityLabel(item.prompt)
            }
            HStack(spacing: 8) {
                Text(item.prompt)
                    .font(.system(size: 12))
                    .foregroundStyle(AppStyle.inkMuted)
                    .lineLimit(2)
                    .help(item.prompt)
                Spacer(minLength: 12)
                Button("Copy", action: copy)
                Button("Save…", action: save)
                Button("Done", action: close).keyboardShortcut(.defaultAction)
            }
            .padding(14)
        }
        .frame(minWidth: 420, maxWidth: 900, minHeight: 320, maxHeight: 780)
        .background(AppStyle.surface)
    }
}
