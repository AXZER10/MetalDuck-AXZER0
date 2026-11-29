import AppKit

final class SettingsViewController: NSViewController {
    var onShortcutChanged: (() -> Void)?

    private let settingsStore: SettingsStore

    private let shortcutToggle = NSSwitch()
    private let recorderField = ShortcutRecorderField()

    private let renderingModelField = ModelFileField(
        kind: .rendering,
        prompt: "Choose the DLSS 5 model package (NeuralRendering-Small.dlssmodel)"
    )
    private let frameGenerationField = ModelFileField(
        kind: .frameGeneration,
        prompt: "Choose the DLSS Frame Generation weights (framegen.safetensors)"
    )
    private let superResolutionField = ModelFileField(
        kind: .superResolution,
        prompt: "Choose the RTX VSR weights (vsr.safetensors)"
    )

    init(settingsStore: SettingsStore) {
        self.settingsStore = settingsStore
        super.init(nibName: nil, bundle: nil)
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    override func loadView() {
        shortcutToggle.controlSize = .small
        shortcutToggle.target = self
        shortcutToggle.action = #selector(handleToggleChanged)

        recorderField.target = self
        recorderField.action = #selector(handleRecorderTapped)
        recorderField.onShortcutChanged = { [weak self] newShortcut in
            guard let self else { return }
            var current = self.settingsStore.shortcut
            current.keyCode = newShortcut.keyCode
            current.modifiers = newShortcut.modifiers
            self.settingsStore.shortcut = current
            ShortcutManager.shared.update(settings: current)
            self.onShortcutChanged?()
        }

        let hint = GlassLabel.make(
            "Click the field, then press a key with ⌘, ⌥, ⌃ or ⇧, or a function key. Delete clears it. \(ShortcutManager.panicDisplay) always stops scaling.",
            font: GlassFont.caption,
            color: .tertiaryLabelColor
        )
        hint.lineBreakMode = .byWordWrapping
        hint.maximumNumberOfLines = 3
        hint.preferredMaxLayoutWidth = 352

        recorderField.widthAnchor.constraint(greaterThanOrEqualToConstant: 140).isActive = true
        let group = SettingsGroup(title: "Keyboard", symbol: "keyboard")
        group.addRow(SettingRow.control("Global shortcut", symbol: "command", help: "Starts or stops scaling from any app.", control: shortcutToggle))
        group.addRow(SettingRow.control("Shortcut", symbol: "record.circle", control: recorderField))

        let models = SettingsGroup(title: "Neural models", symbol: "brain")
        models.addRow(SettingRow.control("DLSS 5", symbol: "wand.and.rays", help: "The .dlssmodel package for Neural Rendering › DLSS 5.", control: renderingModelField))
        models.addRow(SettingRow.control("DLSS Frame Gen", symbol: "sparkles.rectangle.stack", help: "framegen.safetensors, for Frame Generation › Engine › DLSS Frame Gen.", control: frameGenerationField))
        models.addRow(SettingRow.control("RTX VSR", symbol: "arrow.up.left.and.arrow.down.right", help: "vsr.safetensors, for Scaling › Upscaler › RTX VSR 2×.", control: superResolutionField))
        let modelsHint = GlassLabel.make(
            NeuralStage.isAvailable
                ? "MetalDuck ships no NVIDIA models. Prepare these files from your own NVIDIA libraries with MLX-DLSS's mlxdlss-weights tool, then choose them here. They run through MLX-DLSS, a third-party port: this is not an NVIDIA product."
                : "This build was made without the neural stages (METALDUCK_NEURAL=0), so these files are not used.",
            font: GlassFont.caption,
            color: .tertiaryLabelColor
        )
        modelsHint.lineBreakMode = .byWordWrapping
        modelsHint.maximumNumberOfLines = 5
        modelsHint.preferredMaxLayoutWidth = 352

        let stored = settingsStore.neuralModels
        renderingModelField.path = stored.rendering
        frameGenerationField.path = stored.frameGeneration
        superResolutionField.path = stored.superResolution
        renderingModelField.onChange = { [weak self] path in self?.updateModels { $0.rendering = path } }
        frameGenerationField.onChange = { [weak self] path in self?.updateModels { $0.frameGeneration = path } }
        superResolutionField.onChange = { [weak self] path in self?.updateModels { $0.superResolution = path } }

        let body = NSStackView(views: [group, hint, models, modelsHint])
        body.translatesAutoresizingMaskIntoConstraints = false
        body.orientation = .vertical
        body.alignment = .leading
        body.spacing = 10
        for row in body.arrangedSubviews {
            row.leadingAnchor.constraint(equalTo: body.leadingAnchor).isActive = true
            row.trailingAnchor.constraint(equalTo: body.trailingAnchor).isActive = true
        }

        view = GlassSheet.makeView(
            width: 400,
            symbol: "gearshape",
            title: "Settings",
            message: "Control MetalDuck without switching apps.",
            body: body,
            buttons: [GlassButton.push("Done", target: self, action: #selector(handleDone), isDefault: true)]
        )
        applySettings()
    }

    private func updateModels(_ change: (inout NeuralModels) -> Void) {
        var models = settingsStore.neuralModels
        change(&models)
        settingsStore.neuralModels = models
    }

    private func applySettings() {
        let shortcut = settingsStore.shortcut
        shortcutToggle.state = shortcut.enabled ? .on : .off
        recorderField.shortcut = shortcut
        recorderField.isEnabled = shortcut.enabled
    }

    @objc private func handleToggleChanged() {
        var current = settingsStore.shortcut
        current.enabled = shortcutToggle.state == .on
        settingsStore.shortcut = current
        recorderField.isEnabled = current.enabled
        ShortcutManager.shared.update(settings: current)
        onShortcutChanged?()
    }

    @objc private func handleRecorderTapped() {
        recorderField.isRecording = true
    }

    @objc private func handleDone() {
        recorderField.isRecording = false
        dismiss(nil)
    }
}

final class ShortcutRecorderField: NSButton {
    var onShortcutChanged: ((ShortcutSettings) -> Void)?

    var isRecording = false {
        didSet {
            updateAppearance()
            if isRecording {
                window?.makeFirstResponder(self)
            }
        }
    }

    var shortcut: ShortcutSettings? {
        didSet { updateAppearance() }
    }

    override var isEnabled: Bool {
        didSet { updateAppearance() }
    }

    init() {
        super.init(frame: .zero)
        translatesAutoresizingMaskIntoConstraints = false
        bezelStyle = .push
        controlSize = .large
        setButtonType(.momentaryPushIn)
        font = GlassFont.value
        heightAnchor.constraint(greaterThanOrEqualToConstant: 30).isActive = true
        updateAppearance()
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    private func updateAppearance() {
        if isRecording {
            title = "Press a shortcut…"
            bezelColor = .controlAccentColor
            contentTintColor = .white
        } else if let shortcut, shortcut.keyCode != nil {
            title = shortcut.displayString
            bezelColor = nil
            contentTintColor = nil
        } else {
            title = "Record Shortcut"
            bezelColor = nil
            contentTintColor = .secondaryLabelColor
        }
    }

    override func resignFirstResponder() -> Bool {
        isRecording = false
        return true
    }

    override func keyDown(with event: NSEvent) {
        guard isRecording else {
            super.keyDown(with: event)
            return
        }

        if event.keyCode == 51 || event.keyCode == 117 {
            let cleared = ShortcutSettings(enabled: true, keyCode: nil, modifiers: 0)
            shortcut = cleared
            onShortcutChanged?(cleared)
            isRecording = false
            return
        }

        if event.keyCode == 53 {
            isRecording = false
            return
        }

        let modifiers = event.modifierFlags.intersection(.deviceIndependentFlagsMask)
        if !modifiers.isEmpty || isFunctionKey(event.keyCode) {
            let recorded = ShortcutSettings(enabled: true, keyCode: Int(event.keyCode), modifiers: modifiers.rawValue)
            shortcut = recorded
            onShortcutChanged?(recorded)
            isRecording = false
        }
    }

    private func isFunctionKey(_ keyCode: UInt16) -> Bool {
        (122...131).contains(keyCode) || (96...101).contains(keyCode) || (103...111).contains(keyCode)
    }

    override var acceptsFirstResponder: Bool { true }
}

/// A model file the user picks: a button that shows the file's name and opens a file
/// panel, and a button that forgets the file.
final class ModelFileField: NSStackView {
    var onChange: ((String?) -> Void)?
    var path: String? {
        didSet { updateAppearance() }
    }

    private let prompt: String
    private let kind: NeuralModels.Kind
    private let chooseButton = NSButton(title: "Choose…", target: nil, action: nil)
    private let clearButton = NSButton(title: "", target: nil, action: nil)

    init(kind: NeuralModels.Kind, prompt: String) {
        self.kind = kind
        self.prompt = prompt
        super.init(frame: .zero)
        translatesAutoresizingMaskIntoConstraints = false
        orientation = .horizontal
        spacing = 4

        chooseButton.bezelStyle = .push
        chooseButton.controlSize = .regular
        chooseButton.lineBreakMode = .byTruncatingMiddle
        chooseButton.target = self
        chooseButton.action = #selector(handleChoose)
        chooseButton.widthAnchor.constraint(lessThanOrEqualToConstant: 170).isActive = true

        clearButton.image = GlassSymbol.image("xmark.circle.fill", size: 12)
        clearButton.isBordered = false
        clearButton.contentTintColor = .tertiaryLabelColor
        clearButton.toolTip = "Forget this file"
        clearButton.setAccessibilityLabel("Forget this file")
        clearButton.target = self
        clearButton.action = #selector(handleClear)

        addArrangedSubview(chooseButton)
        addArrangedSubview(clearButton)
        updateAppearance()
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    private func updateAppearance() {
        if let path, !path.isEmpty {
            let problem = NeuralModels.problem(with: path, as: kind)
            chooseButton.title = (path as NSString).lastPathComponent + (problem == nil ? "" : " (not usable)")
            chooseButton.toolTip = problem.map { "\($0)\n\(path)" } ?? path
            clearButton.isHidden = false
        } else {
            chooseButton.title = "Choose…"
            chooseButton.toolTip = prompt
            clearButton.isHidden = true
        }
    }

    @objc private func handleChoose() {
        let panel = NSOpenPanel()
        panel.message = prompt
        panel.canChooseFiles = true
        // A .dlssmodel package is a folder.
        panel.canChooseDirectories = true
        panel.treatsFilePackagesAsDirectories = false
        panel.allowsMultipleSelection = false
        if let path, !path.isEmpty {
            panel.directoryURL = URL(fileURLWithPath: path).deletingLastPathComponent()
        }
        guard panel.runModal() == .OK, let url = panel.url else { return }
        if let problem = NeuralModels.problem(with: url.path, as: kind) {
            let alert = NSAlert()
            alert.messageText = "That file can't be used here"
            alert.informativeText = "\(problem)\n\nPrepared models are looked for in \(NeuralModels.defaultFolder.path)."
            alert.runModal()
            return
        }
        path = url.path
        onChange?(path)
    }

    @objc private func handleClear() {
        path = nil
        onChange?(nil)
    }
}
