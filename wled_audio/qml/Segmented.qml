// A row of choices; one is current (a raised tile with a lit lamp before its text).
// options: [{key, text}]; `picked(key)` when one is chosen. Keyboard: like radio buttons, Tab
// reaches the current choice and the arrow keys choose the one before or after it.
import QtQuick
import QtQuick.Controls
import QtQuick.Templates as T

Item {
    id: root
    property var options: []
    property string current: ""
    property var tips: ({})
    property bool wrap: false                      // too narrow: the choices go on to a second line
    property string label: ""                      // what is being chosen, for screen readers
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

    Accessible.role: Accessible.Grouping
    Accessible.name: label

    function indexOf(key) {
        for (var i = 0; i < options.length; i++)
            if (options[i].key === key)
                return i
        return -1
    }
    function step(d) {
        if (!options.length)
            return
        var i = (Math.max(0, indexOf(current)) + d + options.length) % options.length
        picked(options[i].key)
        var it = cells.itemAt(i)
        if (it)
            it.forceActiveFocus(Qt.TabFocusReason)
    }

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
            delegate: T.AbstractButton {
                id: cell
                required property var modelData
                readonly property bool sel: modelData.key === root.current
                readonly property string tip: root.tips[modelData.key] || ""
                width: txt.implicitWidth + 30 + (sel ? 14 : 0)
                height: Math.max(30, txt.implicitHeight + 12)
                hoverEnabled: true
                focusPolicy: sel ? Qt.StrongFocus : Qt.ClickFocus      // Tab reaches only the current one
                text: modelData.text

                Accessible.role: Accessible.RadioButton
                Accessible.name: text
                Accessible.description: tip
                Accessible.checkable: true
                Accessible.checked: sel
                Keys.onLeftPressed: root.step(-1)
                Keys.onUpPressed: root.step(-1)
                Keys.onRightPressed: root.step(1)
                Keys.onDownPressed: root.step(1)
                onClicked: root.picked(modelData.key)

                Behavior on width { NumberAnimation { duration: 150; easing.type: Easing.OutCubic } }
                background: Rectangle {
                    radius: 7
                    color: cell.sel ? "#1d1d25" : (cell.hovered ? Theme.hover : "transparent")
                    Behavior on color { ColorAnimation { duration: 120 } }
                    FocusRing { target: cell; inner: 7 }
                }
                contentItem: Item {
                    Led {
                        x: 15 - cell.leftPadding
                        width: 6
                        height: 6
                        anchors.verticalCenter: parent.verticalCenter
                        visible: opacity > 0
                        opacity: cell.sel ? 1 : 0
                        Behavior on opacity { NumberAnimation { duration: 120 } }
                    }
                    Text {
                        id: txt
                        anchors.verticalCenter: parent.verticalCenter
                        anchors.horizontalCenter: parent.horizontalCenter
                        anchors.horizontalCenterOffset: cell.sel ? 7 : 0
                        text: cell.text
                        color: cell.sel ? Theme.text : Theme.text2
                        font.pixelSize: Theme.fs(14)
                    }
                }
                padding: 0
                ToolTip.visible: (hovered || visualFocus) && tip !== ""
                ToolTip.text: tip
                ToolTip.delay: visualFocus ? 0 : 500
            }
        }
    }
}
