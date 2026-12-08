// A row of choices; one is current (a raised tile with a lit lamp before its text).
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
        radius: 10
        color: "#121217"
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
                width: label.implicitWidth + 30 + (sel ? 14 : 0)
                height: 30
                radius: 7
                color: sel ? "#1d1d25" : (hover.hovered ? Theme.hover : "transparent")
                Behavior on color { ColorAnimation { duration: 120 } }
                Behavior on width { NumberAnimation { duration: 150; easing.type: Easing.OutCubic } }
                Led {
                    x: 15
                    width: 6
                    height: 6
                    anchors.verticalCenter: parent.verticalCenter
                    visible: opacity > 0
                    opacity: cell.sel ? 1 : 0
                    Behavior on opacity { NumberAnimation { duration: 120 } }
                }
                Text {
                    id: label
                    anchors.verticalCenter: parent.verticalCenter
                    anchors.horizontalCenter: parent.horizontalCenter
                    anchors.horizontalCenterOffset: cell.sel ? 7 : 0
                    text: cell.modelData.text
                    color: cell.sel ? Theme.text : Theme.text2
                    font.pixelSize: 14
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
