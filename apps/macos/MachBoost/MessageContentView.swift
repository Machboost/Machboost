import AppKit
import SwiftUI

extension EnvironmentValues {
    /// Whether message text spans its column, or only takes the width it needs, as in a bubble.
    @Entry var messageFillsWidth = true
}

struct MessageContentView: View {
    @Environment(\.messageFillsWidth) private var fillsWidth
    private static let listIndent: CGFloat = 21
    /// Items of a list sit closer together than paragraphs do.
    private static let tightList: CGFloat = -5
    let content: String

    var body: some View {
        VStack(alignment: .leading, spacing: 13) {
            ForEach(Array(markdownBlocks.enumerated()), id: \.offset) { _, block in
                switch block {
                case let .paragraph(text):
                    prose(text)
                case let .heading(level, text):
                    Text(markdown: text)
                        .font(headingFont(level))
                        .textSelection(.enabled)
                        .fixedSize(horizontal: false, vertical: true)
                        .frame(maxWidth: fillsWidth ? .infinity : nil, alignment: .leading)
                        .padding(.top, 6)
                case let .bullet(depth, text):
                    HStack(alignment: .firstTextBaseline, spacing: 9) {
                        // A text dot keeps to the line of the words, whatever their size.
                        Text(depth == 0 ? "●" : "○")
                            .font(.system(size: 6.5))
                            .baselineOffset(3)
                            .foregroundStyle(AppStyle.inkMuted)
                            .frame(width: 12)
                        prose(text)
                    }
                    .padding(.leading, CGFloat(depth) * Self.listIndent)
                    .padding(.top, Self.tightList)
                case let .numbered(depth, marker, text):
                    HStack(alignment: .firstTextBaseline, spacing: 9) {
                        Text(marker)
                            .font((fillsWidth ? AppStyle.prose : AppStyle.bubble).monospacedDigit())
                            .foregroundStyle(AppStyle.inkMuted)
                            .frame(minWidth: 18, alignment: .trailing)
                        prose(text)
                    }
                    .padding(.leading, CGFloat(depth) * Self.listIndent)
                    .padding(.top, Self.tightList)
                case let .quote(text):
                    HStack(alignment: .top, spacing: 10) {
                        Rectangle()
                            .fill(AppStyle.line)
                            .frame(width: 2)
                        prose(text)
                            .foregroundStyle(AppStyle.inkMuted)
                    }
                case let .code(language, code):
                    CodeBlockView(language: language, code: code)
                case let .table(header, rows):
                    TableView(header: header, rows: rows)
                case .rule:
                    Rectangle().fill(AppStyle.line).frame(height: 1).padding(.vertical, 6)
                }
            }
        }
        .frame(maxWidth: fillsWidth ? .infinity : nil, alignment: .leading)
    }

    private var markdownBlocks: [MarkdownBlock] {
        MarkdownBlock.parse(content)
    }

    private func prose(_ text: String) -> some View {
        Text(markdown: text)
            .font(fillsWidth ? AppStyle.prose : AppStyle.bubble)
            .textSelection(.enabled)
            .lineSpacing(fillsWidth ? 5 : 3.5)
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: fillsWidth ? .infinity : nil, alignment: .leading)
    }

    private func headingFont(_ level: Int) -> Font {
        switch level {
        case 1: .system(size: 21, weight: .semibold)
        case 2: .system(size: 18, weight: .semibold)
        default: .system(size: 15, weight: .semibold)
        }
    }
}

private struct CodeBlockView: View {
    let language: String
    let code: String
    @State private var copied = false

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 7) {
                Text(language.isEmpty ? "code" : language)
                    .font(.system(size: 12))
                    .foregroundStyle(AppStyle.inkMuted)
                Spacer()
                Button {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(code, forType: .string)
                    copied = true
                } label: {
                    Image(systemName: copied ? "checkmark" : "doc.on.doc")
                }
                .buttonStyle(AppIconButtonStyle(selected: copied))
                .accessibilityLabel(copied ? "Copied code" : "Copy code")
                .help("Copy code")
                .task(id: copied) {
                    guard copied else { return }
                    try? await Task.sleep(for: .seconds(2))
                    guard !Task.isCancelled else { return }
                    copied = false
                }
            }
            .padding(.leading, 14)
            .padding(.trailing, 6)
            .frame(height: 36)

            ScrollView(.horizontal) {
                Text(CodeColors.colored(code, language: language))
                    .font(.system(size: 12.5, design: .monospaced))
                    .lineSpacing(4.5)
                    .textSelection(.enabled)
                    .padding(.horizontal, 14)
                    .padding(.bottom, 14)
                    .frame(minWidth: 0, maxWidth: .infinity, alignment: .leading)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(AppStyle.inset.opacity(0.75), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
    }
}

/// Rows and columns that a model wrote, scrolling sideways when they do not fit.
private struct TableView: View {
    let header: [String]
    let rows: [[String]]

    var body: some View {
        ViewThatFits(in: .horizontal) {
            grid
            ScrollView(.horizontal, showsIndicators: false) { grid }
        }
        .overlay { RoundedRectangle(cornerRadius: 10, style: .continuous).strokeBorder(AppStyle.line, lineWidth: 1) }
        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
    }

    private var grid: some View {
        Grid(alignment: .topLeading, horizontalSpacing: 0, verticalSpacing: 0) {
            GridRow { ForEach(Array(header.enumerated()), id: \.offset) { cell($1, isHeader: true) } }
            ForEach(Array(rows.enumerated()), id: \.offset) { _, row in
                Rectangle().fill(AppStyle.line).frame(height: 1).gridCellUnsizedAxes(.horizontal)
                GridRow { ForEach(Array(row.enumerated()), id: \.offset) { cell($1, isHeader: false) } }
            }
        }
    }

    private func cell(_ text: String, isHeader: Bool) -> some View {
        Text(markdown: text)
            .font(.system(size: 13.5, weight: isHeader ? .semibold : .regular).monospacedDigit())
            .textSelection(.enabled)
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: 320, alignment: .leading)
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
    }
}

private extension Text {
    init(markdown: String) {
        if var attributed = try? AttributedString(
            markdown: markdown,
            options: .init(interpretedSyntax: .full)
        ) {
            for run in attributed.runs where run.inlinePresentationIntent?.contains(.code) == true {
                attributed[run.range].backgroundColor = AppStyle.inset
            }
            self.init(attributed)
        } else {
            self.init(markdown)
        }
    }
}
