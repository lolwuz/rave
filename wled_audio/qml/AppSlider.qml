// A slider: a dark rail, the accent lit up to the handle, a dark handle with a glowing core.
import QtQuick
import QtQuick.Templates as T

T.Slider {
    id: control
    implicitWidth: 200
    implicitHeight: 32
    hoverEnabled: true
    focusPolicy: Qt.StrongFocus
    property string label: ""              // what it sets, for screen readers
    property string valueText: ""          // how its value reads ("40 %"), for screen readers
    Accessible.name: label
    Accessible.description: valueText

    background: Item {
        Rectangle {                                 // the rail
            x: 10
            width: parent.width - 20
            height: 4
            radius: 2
            anchors.verticalCenter: parent.verticalCenter
            color: Theme.ledOff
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
        color: "#26262f"
        border.width: 1
        border.color: Qt.rgba(1, 1, 1, 0.12)
        opacity: control.enabled ? 1 : 0.5
        FocusRing { target: control; inner: 10 }
        Led {
            anchors.centerIn: parent
            property real d: control.pressed ? 8 : (control.hovered ? 11 : 9)
            width: d
            height: d
            Behavior on d { NumberAnimation { duration: 110 } }
        }
    }
}
