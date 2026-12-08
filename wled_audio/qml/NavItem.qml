// One entry of the navigation column: an icon, and its name when the column is open.
import QtQuick
import QtQuick.Controls

Item {
    id: root
    property string glyph: ""
    property string text: ""
    property bool current: false
    property bool open: false
    signal clicked()

    width: parent ? parent.width : 48
    height: 40

    Rectangle {
        anchors { fill: parent; leftMargin: 4; rightMargin: 4; topMargin: 2; bottomMargin: 2 }
        radius: 5
        color: root.current ? Theme.ink(0.06) : (hover.hovered ? Theme.hover : "transparent")
        Rectangle {
            x: 0
            width: 3
            height: root.current ? 16 : 0
            radius: 1.5
            color: Theme.accentFill
            anchors.verticalCenter: parent.verticalCenter
            Behavior on height { NumberAnimation { duration: 150; easing.type: Easing.OutCubic } }
        }
    }
    Glyph { name: root.glyph; x: 16; width: 16; anchors.verticalCenter: parent.verticalCenter }
    Body {
        x: 48
        anchors.verticalCenter: parent.verticalCenter
        text: root.text
        opacity: root.open ? 1 : 0
        visible: opacity > 0
        Behavior on opacity { NumberAnimation { duration: 120 } }
    }
    HoverHandler { id: hover }
    TapHandler { onTapped: root.clicked() }
    ToolTip.visible: hover.hovered && !root.open && root.text !== ""
    ToolTip.text: root.text
    ToolTip.delay: 400
}
