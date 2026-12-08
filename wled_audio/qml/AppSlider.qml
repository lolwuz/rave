// A slider in the Windows 11 look: a thin rail, the accent up to the handle, a round handle.
import QtQuick
import QtQuick.Templates as T

T.Slider {
    id: control
    implicitWidth: 200
    implicitHeight: 32
    hoverEnabled: true

    background: Item {
        Rectangle {                                 // the rail
            x: 10
            width: parent.width - 20
            height: 4
            radius: 2
            anchors.verticalCenter: parent.verticalCenter
            color: Theme.ink(Theme.dark ? 0.55 : 0.45)
            opacity: control.enabled ? 1 : 0.4
            Rectangle {
                width: control.visualPosition * parent.width
                height: parent.height
                radius: 2
                color: Theme.accentFill
            }
        }
    }
    handle: Rectangle {
        x: control.visualPosition * (control.width - width)
        anchors.verticalCenter: parent.verticalCenter
        width: 20
        height: 20
        radius: 10
        color: Theme.dark ? "#454545" : "#ffffff"
        border.width: 1
        border.color: Theme.ink(0.14)
        opacity: control.enabled ? 1 : 0.5
        Rectangle {
            anchors.centerIn: parent
            property real d: control.pressed ? 9 : (control.hovered ? 13 : 11)
            width: d
            height: d
            radius: d / 2
            color: Theme.accentFill
            Behavior on d { NumberAnimation { duration: 110 } }
        }
    }
}
