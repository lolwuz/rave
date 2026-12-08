// A level as a row of LED segments. `muted` lights them grey (runners-up), so the leading
// value stands out.
import QtQuick

Item {
    id: root
    property real value: 0
    property bool muted: false
    property int segments: 20
    implicitHeight: 8
    readonly property int lit: Math.round(segments * Math.max(0, Math.min(1, value)))

    Row {
        anchors.fill: parent
        spacing: 2
        Repeater {
            model: root.segments
            delegate: Rectangle {
                required property int index
                width: (root.width - (root.segments - 1) * 2) / root.segments
                height: root.height
                radius: 2
                color: index < root.lit ? (root.muted ? "#5c5c68" : Theme.accent) : Theme.ledOff
            }
        }
    }
}
