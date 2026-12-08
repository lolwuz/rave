// The keyboard focus outline: a white ring around a control that got focus from the keyboard
// (Tab, arrows). A mouse click shows no ring.
import QtQuick

Rectangle {
    property Item target: parent
    property real inner: 8                 // the control's own corner radius
    anchors.fill: parent
    anchors.margins: -3
    radius: inner + 3
    color: "transparent"
    border.width: 2
    border.color: Theme.text
    visible: target !== null && target.visualFocus === true
    Accessible.ignored: true
}
