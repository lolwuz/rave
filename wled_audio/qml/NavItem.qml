// One entry of the navigation column: an icon, and its name when the column is open.
// The current page has a lit lamp on its left edge. Keyboard: Tab or the arrow keys move
// between entries, Space or Enter opens one.
import QtQuick
import QtQuick.Controls
import QtQuick.Templates as T

T.AbstractButton {
    id: root
    property string glyph: ""
    property bool current: false
    property bool open: false
    property string label: ""             // the name for screen readers when there is no text

    width: parent ? parent.width : 48
    height: Math.max(42, name.implicitHeight + 18)
    hoverEnabled: true
    focusPolicy: Qt.StrongFocus

    Accessible.role: Accessible.PageTab
    Accessible.name: text !== "" ? text : label
    Accessible.selected: current
    Keys.onReturnPressed: clicked()
    Keys.onEnterPressed: clicked()
    Keys.onDownPressed: nextItemInFocusChain(true).forceActiveFocus(Qt.TabFocusReason)
    Keys.onUpPressed: nextItemInFocusChain(false).forceActiveFocus(Qt.BacktabFocusReason)

    background: Item {
        Rectangle {
            anchors { fill: parent; leftMargin: 5; rightMargin: 5; topMargin: 2; bottomMargin: 2 }
            radius: 9
            color: root.current ? "#16161c" : (root.hovered ? Theme.hover : "transparent")
            FocusRing { target: root; inner: 9 }
        }
        Led {
            x: 3
            width: 4
            height: root.current ? 8 : 0
            radius: 2
            visible: height > 0
            anchors.verticalCenter: parent.verticalCenter
            Behavior on height { NumberAnimation { duration: 150; easing.type: Easing.OutCubic } }
        }
    }
    contentItem: Item {
        Glyph {
            name: root.glyph
            x: 16 - root.leftPadding
            width: 16
            anchors.verticalCenter: parent.verticalCenter
            color: root.current || root.hovered ? Theme.text : Theme.text3
        }
        Body {
            id: name
            x: 48 - root.leftPadding
            anchors.verticalCenter: parent.verticalCenter
            text: root.text
            color: root.current ? Theme.text : Theme.text2
            opacity: root.open ? 1 : 0
            visible: opacity > 0
            Behavior on opacity { NumberAnimation { duration: 120 } }
        }
    }
    leftPadding: 0
    rightPadding: 0
    ToolTip.visible: (hovered || visualFocus) && !open && text !== ""
    ToolTip.text: text
    ToolTip.delay: visualFocus ? 0 : 400
}
