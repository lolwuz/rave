// One entry of the navigation column: an icon, and its name when the column is open.
// The current page has a lit lamp on its left edge.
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
    height: 42

    Rectangle {
        anchors { fill: parent; leftMargin: 5; rightMargin: 5; topMargin: 2; bottomMargin: 2 }
        radius: 9
        color: root.current ? "#16161c" : (hover.hovered ? Theme.hover : "transparent")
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
    Glyph {
        name: root.glyph
        x: 16
        width: 16
        anchors.verticalCenter: parent.verticalCenter
        color: root.current || hover.hovered ? Theme.text : Theme.text3
    }
    Body {
        x: 48
        anchors.verticalCenter: parent.verticalCenter
        text: root.text
        color: root.current ? Theme.text : Theme.text2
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
