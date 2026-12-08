// A page with tabs: its title, a row of tabs, and the open tab's page under them. A tab's page
// is built the first time it is opened. The window keeps which tab is open (win.tabOf), so a
// jump to a tab from elsewhere (backend.goto("game")) opens the right one.
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Item {
    id: root
    property string key: ""                // this page's key in Main.qml
    property string title: ""
    property var tabs: []                  // [{key, text, file}]
    readonly property string current: ApplicationWindow.window ? (ApplicationWindow.window.tabOf[key] || tabs[0].key) : tabs[0].key

    RowLayout {
        id: head
        x: 36
        y: 24
        width: parent.width - 72
        spacing: 24
        Head { text: root.title }
        Segmented {
            label: root.title + " tabs"
            options: root.tabs
            current: root.current
            onPicked: function(k) { ApplicationWindow.window.show(k) }
            Layout.alignment: Qt.AlignVCenter
        }
        Item { Layout.fillWidth: true }
    }
    StackLayout {
        anchors { left: parent.left; right: parent.right; top: head.bottom; bottom: parent.bottom; topMargin: 4 }
        currentIndex: root.tabs.findIndex(function(t) { return t.key === root.current })
        Repeater {
            model: root.tabs
            delegate: Loader {
                required property var modelData
                property bool seen: false
                readonly property bool open: root.current === modelData.key
                onOpenChanged: if (open) seen = true
                Component.onCompleted: if (open) seen = true
                active: seen
                source: modelData.file
            }
        }
    }
}
