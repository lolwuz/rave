// A small (i) button that opens or closes a longer explanation. Click, or Tab to it and press
// Space or Enter; screen readers hear "More about <topic>".
import QtQuick
import QtQuick.Controls
import QtQuick.Templates as T

T.AbstractButton {
    id: root
    property string topic: ""
    checkable: true
    hoverEnabled: true
    focusPolicy: Qt.StrongFocus
    implicitWidth: 22
    implicitHeight: 22
    Accessible.role: Accessible.Button
    Accessible.name: "More about " + topic
    Accessible.checkable: true
    Accessible.checked: checked
    Keys.onReturnPressed: toggle()
    Keys.onEnterPressed: toggle()

    background: Rectangle {
        radius: width / 2
        color: root.checked ? Theme.glow(0.18) : (root.hovered ? Theme.hover : "transparent")
        border.width: 1
        border.color: root.checked ? Theme.accent : Qt.rgba(1, 1, 1, 0.16)
        FocusRing { target: root; inner: width / 2 }
    }
    contentItem: Text {
        text: Theme.glyphs.info
        font.family: Theme.iconFont
        font.pixelSize: 12
        color: root.checked ? Theme.accent : Theme.text2
        horizontalAlignment: Text.AlignHCenter
        verticalAlignment: Text.AlignVCenter
    }
    padding: 0
    ToolTip.visible: (hovered || visualFocus) && !checked
    ToolTip.text: "More about " + topic
    ToolTip.delay: visualFocus ? 0 : 500
}
