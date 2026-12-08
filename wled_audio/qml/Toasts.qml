// Short messages in the top right corner (a strip connected, a model downloaded...).
import QtQuick
import QtQuick.Layouts

Column {
    id: root
    spacing: 8
    width: 380
    readonly property var kinds: ({
        success: { glyph: "ok", color: "#3fb950" }, info: { glyph: "info", color: "#58a6ff" },
        warning: { glyph: "warn", color: "#e3a33b" }, error: { glyph: "error", color: "#f85149" } })

    function show(kind, title, text, ms) {
        list.append({ kind: kind, title: title, text: text, ms: ms })
    }

    ListModel { id: list }
    Repeater {
        model: list
        delegate: Rectangle {
            id: toast
            required property int index
            required property string kind
            required property string title
            required property string text
            required property int ms
            readonly property var look: root.kinds[kind] || root.kinds.info
            width: root.width
            height: body.implicitHeight + 24
            radius: 7
            color: Theme.dark ? "#2e2e2e" : "#fbfbfb"
            border.width: 1
            border.color: Theme.line
            opacity: 0
            Component.onCompleted: opacity = 1
            Behavior on opacity { NumberAnimation { duration: 160 } }
            Timer { interval: toast.ms; running: true; onTriggered: leave.start() }
            SequentialAnimation {
                id: leave
                NumberAnimation { target: toast; property: "opacity"; to: 0; duration: 200 }
                ScriptAction { script: list.remove(toast.index) }
            }
            RowLayout {
                id: body
                anchors { left: parent.left; right: parent.right; verticalCenter: parent.verticalCenter; margins: 14 }
                spacing: 12
                Glyph { name: toast.look.glyph; color: toast.look.color; Layout.alignment: Qt.AlignTop }
                ColumnLayout {
                    Layout.fillWidth: true
                    spacing: 2
                    Strong { text: toast.title }
                    Caption { text: toast.text; wrapMode: Text.WordWrap; Layout.fillWidth: true; color: Theme.text2 }
                }
            }
            TapHandler { onTapped: leave.start() }
        }
    }
}
