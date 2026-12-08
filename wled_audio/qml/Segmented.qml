// A row of choices; one is current (a brighter tile with an accent line under its text).
// options: [{key, text}]; `picked(key)` when one is clicked.
import QtQuick
import QtQuick.Controls

Item {
    id: root
    property var options: []
    property string current: ""
    property var tips: ({})
    property bool wrap: false                      // too narrow: the choices go on to a second line
    signal picked(string key)

    // the width of all choices on one line
    readonly property real natural: {
        var w = 0
        for (var i = 0; i < cells.count; i++) {
            var it = cells.itemAt(i)
            if (it)
                w += it.width + 2
        }
        return Math.max(0, w - 2)
    }
    implicitHeight: row.height + 6
    implicitWidth: natural + 6

    Rectangle {
        anchors.fill: parent
        radius: 6
        color: Theme.dark ? Qt.rgba(1, 1, 1, 0.035) : Qt.rgba(1, 1, 1, 0.6)
        border.width: 1
        border.color: Theme.line
    }
    Flow {
        id: row
        x: 3
        y: 3
        width: root.wrap ? Math.max(60, root.width - 6) : root.natural + 1
        spacing: 2
        Repeater {
            id: cells
            model: root.options
            delegate: Rectangle {
                id: cell
                required property var modelData
                readonly property bool sel: modelData.key === root.current
                width: label.implicitWidth + 28
                height: 30
                radius: 5
                color: sel ? (Theme.dark ? Qt.rgba(1, 1, 1, 0.085) : "#ffffff") : (hover.hovered ? Theme.hover : "transparent")
                Behavior on color { ColorAnimation { duration: 120 } }
                Text {
                    id: label
                    anchors.centerIn: parent
                    text: cell.modelData.text
                    color: Theme.text
                    font.pixelSize: 14
                }
                Rectangle {
                    width: cell.sel ? 16 : 0
                    height: 3
                    radius: 1.5
                    color: Theme.accentFill
                    opacity: cell.sel ? 1 : 0
                    anchors.horizontalCenter: parent.horizontalCenter
                    anchors.bottom: parent.bottom
                    Behavior on width { NumberAnimation { duration: 150; easing.type: Easing.OutCubic } }
                    Behavior on opacity { NumberAnimation { duration: 120 } }
                }
                HoverHandler { id: hover }
                TapHandler { onTapped: root.picked(cell.modelData.key) }
                ToolTip.visible: hover.hovered && (root.tips[cell.modelData.key] || "") !== ""
                ToolTip.text: root.tips[cell.modelData.key] || ""
                ToolTip.delay: 500
            }
        }
    }
}
