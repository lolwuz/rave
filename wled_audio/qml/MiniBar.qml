// A thin progress bar. `muted` draws it grey (runners-up), so the leading value stands out.
import QtQuick

Item {
    id: root
    property real value: 0
    property bool muted: false
    implicitHeight: 6
    Rectangle { y: 2; width: parent.width; height: 2; radius: 1; color: Theme.ink(0.086) }
    Rectangle {
        visible: root.value > 0
        width: Math.max(height, parent.width * Math.max(0, Math.min(1, root.value)))
        height: parent.height
        radius: height / 2
        Behavior on width { NumberAnimation { duration: 120 } }
        gradient: Gradient {
            orientation: Gradient.Horizontal
            GradientStop { position: 0; color: root.muted ? Theme.ink(0.3) : Qt.rgba(Theme.accent.r, Theme.accent.g, Theme.accent.b, 0.59) }
            GradientStop { position: 1; color: root.muted ? Theme.ink(0.3) : Theme.accent }
        }
    }
}
