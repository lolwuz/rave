// Tick the Home Assistant lights that join the show, room by room. The order here is the
// order they take along the strip, so a room's lights get neighbouring colours.
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Dialog {
    id: root
    anchors.centerIn: Overlay.overlay
    modal: true
    width: 560
    title: "Lights that join the show"

    function show(rows) {
        lights.clear()
        for (var i = 0; i < rows.length; i++)
            lights.append(rows[i])
        open()
    }
    function setAll(on) {
        for (var i = 0; i < lights.count; i++)
            lights.setProperty(i, "checked", on)
    }
    onAccepted: {
        var ids = []
        for (var i = 0; i < lights.count; i++)
            if (lights.get(i).checked)
                ids.push(lights.get(i).eid)
        backend.haPicked(ids)
    }

    ListModel { id: lights }
    ColumnLayout {
        width: root.availableWidth
        spacing: 10
        Caption {
            text: "Each light takes the colour of its own part of the strip. Afterwards they get back what they were doing."
            wrapMode: Text.WordWrap
            Layout.fillWidth: true
        }
        Body { visible: lights.count === 0; text: "Home Assistant has no lights for this token." }
        ListView {
            id: view
            Layout.fillWidth: true
            Layout.preferredHeight: Math.min(420, contentHeight)
            clip: true
            model: lights
            boundsBehavior: Flickable.StopAtBounds
            ScrollBar.vertical: ScrollBar { }
            section.property: "room"
            section.delegate: Strong {
                required property string section
                text: section
                topPadding: 10
                bottomPadding: 4
            }
            delegate: CheckBox {
                required property int index
                required property string eid
                required text
                required checked
                width: view.width - 12
                onToggled: lights.setProperty(index, "checked", checked)
                Accessible.description: eid
                ToolTip.visible: hovered || visualFocus
                ToolTip.text: eid
                ToolTip.delay: 600
            }
        }
        RowLayout {
            spacing: 8
            AppButton { text: "All"; onClicked: root.setAll(true) }
            AppButton { text: "None"; onClicked: root.setAll(false) }
            Item { Layout.fillWidth: true }
            AppButton { text: "Cancel"; onClicked: root.reject() }
            AppButton { text: "Use these lights"; primary: true; onClicked: root.accept() }
        }
    }
}
