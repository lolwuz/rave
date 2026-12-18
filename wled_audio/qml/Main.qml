// The RAVE window: a navigation column, the selector for what drives the lights, and the pages.
// A page is built the first time it is opened. Play and Setup are pages with tabs: a tab has
// its own key (controller, game / devices, screen, house), and show() takes either kind.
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
        { key: "songs", glyph: "library", text: "Song data", file: "SongDataPage.qml" },
        { key: "show", glyph: "color", text: "Show", file: "ShowPage.qml" },
        { key: "play", glyph: "game", text: "Play", file: "PlayPage.qml" },
        { key: "setup", glyph: "speakers", text: "Setup", file: "SetupPage.qml" },
        { key: "settings", glyph: "setting", text: "Settings", file: "SettingsPage.qml" }
    ]
    readonly property var tabParent: ({ controller: "play", game: "play", devices: "setup", screen: "setup", house: "setup" })
    property var tabOf: ({ play: "controller", setup: "devices" })      // the open tab of each tabbed page

    function show(key) {
        var top = tabParent[key] || key
        if (tabParent[key]) {
            var t = Object.assign({}, tabOf)
            t[top] = key
            tabOf = t
        }
        page = top
        backend.setPage(tabOf[top] || top)       // the bridge only paints what the open tab shows
    }
    function confirm(title, text, action) { confirmDialog.ask(title, text, action) }
    function askUpdate() {
        confirm("Update to RAVE " + L.update_version + "?",
                "RAVE will download " + L.update_mb + " MB, save your settings and restart. The lights will pause briefly.",
                function() { backend.installUpdate() })
    }

    onClosing: function(close) { close.accepted = backend.closing() }
    Component.onCompleted: {
        Theme.iconFont = K.iconFont
        Theme.textScale = K.textScale
    }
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

        NavItem { y: 6; glyph: "menu"; label: win.navOpen ? "Close the navigation" : "Open the navigation"; onClicked: win.navOpen = !win.navOpen }
        Column {
            y: 52
            width: parent.width
            Repeater {
                model: win.pages.slice(0, -1)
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
        height: Math.max(52, power.implicitHeight + 16)
        anchors { left: nav.right; right: parent.right; top: parent.top }
        Segmented {
            id: power
            x: 4
            label: "What drives the lights"
            anchors.verticalCenter: parent.verticalCenter
            options: K.power
            tips: K.powerTips
            current: L.power
            onPicked: function(key) { backend.setPower(key) }
        }
        AppButton {
            anchors { right: parent.right; rightMargin: 16; verticalCenter: parent.verticalCenter }
            visible: L.update_version !== "" && x > power.x + power.width + 8
            primary: true
            glyph: "download"
            enabled: !L.update_busy
            text: L.update_busy ? L.update_status : "Update to " + L.update_version
            onClicked: win.askUpdate()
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
