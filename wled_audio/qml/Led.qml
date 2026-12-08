// A small lamp: lit, it glows in its colour; off, it is a dark dot. The Stage look's marker
// for "this one is on" (current page, chosen option, the beat).
import QtQuick
import QtQuick.Effects

Item {
    id: root
    property bool on: true
    property color color: Theme.accent
    property real radius: Math.min(width, height) / 2
    implicitWidth: 6
    Accessible.ignored: true
    implicitHeight: 6

    RectangularShadow {
        anchors.fill: lamp
        radius: root.radius
        blur: 8
        spread: 1
        color: root.color
        opacity: root.on ? 0.85 : 0
        Behavior on opacity { NumberAnimation { duration: 120 } }
    }
    Rectangle {
        id: lamp
        anchors.fill: parent
        radius: root.radius
        color: root.on ? root.color : Theme.ledOff
    }
}
