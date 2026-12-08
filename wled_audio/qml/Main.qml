// The RAVE window: a navigation column, the Screen / Music / MIDI / Off selector, and the pages.
// A page is built the first time it is opened.
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

ApplicationWindow {
    id: win
    width: 1240
    height: 900
    minimumWidth: 960
    minimumHeight: 660
    title: "RAVE"
    color: Theme.bg
    // the Fluent controls (switches, lists, tooltips) take the song's colour too
    palette.accent: Theme.accent
    palette.highlight: Theme.accent
    palette.highlightedText: Theme.accentInk

    property string page: "home"
    property bool navOpen: false
    readonly property var pages: [
        { key: "home", glyph: "home", text: "Now playing", file: "HomePage.qml" },
        { key: "visualizer", glyph: "view", text: "Visualizer", file: "VisualizerPage.qml" },
        { key: "lights", glyph: "color", text: "Lights", file: "LightsPage.qml" },
        { key: "controller", glyph: "game", text: "Controller", file: "ControllerPage.qml" },
        { key: "game", glyph: "play", text: "Pad game", file: "GamePage.qml" },
        { key: "screen", glyph: "video", text: "Screen", file: "ScreenPage.qml" },
        { key: "devices", glyph: "speakers", text: "Devices", file: "DevicesPage.qml" },
        { key: "settings", glyph: "setting", text: "Settings", file: "SettingsPage.qml" }
    ]

    function show(key) {
        page = key
        backend.setPage(key)
    }
    function confirm(title, text, action) { confirmDialog.ask(title, text, action) }

    onClosing: function(close) { close.accepted = backend.closing() }
    Component.onCompleted: Theme.iconFont = K.iconFont
    Binding { target: Theme; property: "accent"; value: L.accent || K.accent }

    Connections {
        target: backend
        function onToast(kind, title, text, ms) { toasts.show(kind, title, text, ms) }
        function onPickLights(rows) { lightsDialog.show(rows) }
        function onGoto(key) { win.show(key) }
    }

    // ---- navigation
    Item {
        id: nav
        width: win.navOpen ? 220 : 48
        anchors { left: parent.left; top: parent.top; bottom: parent.bottom }
        clip: true
        Behavior on width { NumberAnimation { duration: 160; easing.type: Easing.OutCubic } }

        NavItem { y: 6; glyph: "menu"; text: ""; onClicked: win.navOpen = !win.navOpen }
        Column {
            y: 52
            width: parent.width
            Repeater {
                model: win.pages.slice(0, 7)
                delegate: NavItem {
                    required property var modelData
                    glyph: modelData.glyph
                    text: modelData.text
                    open: win.navOpen
                    current: win.page === modelData.key
                    onClicked: win.show(modelData.key)
                }
            }
        }
        NavItem {
            anchors.bottom: parent.bottom
            anchors.bottomMargin: 8
            glyph: "setting"
            text: "Settings"
            open: win.navOpen
            current: win.page === "settings"
            onClicked: win.show("settings")
        }
    }

    // ---- the selector above the pages
    Item {
        id: bar
        height: 52
        anchors { left: nav.right; right: parent.right; top: parent.top }
        Segmented {
            x: 4
            anchors.verticalCenter: parent.verticalCenter
            options: K.power
            tips: K.powerTips
            current: L.power
            onPicked: function(key) { backend.setPower(key) }
        }
    }

    // ---- the pages
    Rectangle {
        id: panel
        anchors { left: nav.right; right: parent.right; top: bar.bottom; bottom: parent.bottom; rightMargin: -8; bottomMargin: -8 }
        radius: 8
        color: Theme.panel
        border.width: 1
        border.color: Theme.panelEdge

        StackLayout {
            id: stack
            anchors { fill: parent; rightMargin: 8; bottomMargin: 8; topMargin: 1; leftMargin: 1 }
            currentIndex: win.pages.findIndex(function(p) { return p.key === win.page })
            Repeater {
                model: win.pages
                delegate: Loader {
                    required property var modelData
                    property bool seen: false
                    readonly property bool current: win.page === modelData.key
                    onCurrentChanged: if (current) seen = true
                    Component.onCompleted: if (current) seen = true
                    active: seen
                    source: modelData.file
                }
            }
        }
    }

    Toasts { id: toasts; z: 10; anchors { right: parent.right; top: parent.top; margins: 14 } }
    ConfirmDialog { id: confirmDialog }
    LightsDialog { id: lightsDialog }
}
