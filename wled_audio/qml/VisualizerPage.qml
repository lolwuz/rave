// Visualizer: the GPU picture of the light show, its looks, the display for fullscreen, HDR.
// The picture is its own Direct3D window (visualizer.py), embedded here.
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Item {
    id: root
    // the picture takes the keys when the page opens; F11 also works from the controls
    onVisibleChanged: if (visible) focusLater.restart()
    Component.onCompleted: focusLater.restart()
    Timer { id: focusLater; interval: 150; onTriggered: if (root.visible) vis.focus() }
    Shortcut { sequence: "F11"; enabled: root.visible; onActivated: vis.toggle_fullscreen() }

    ColumnLayout {
        anchors { fill: parent; leftMargin: 36; rightMargin: 36; topMargin: 24; bottomMargin: 28 }
        spacing: 10

        RowLayout {
            spacing: 16
            Head { text: "Visualizer" }
            Caption {
                text: L.v_info
                color: Theme.text2
                elide: Text.ElideLeft
                horizontalAlignment: Text.AlignRight
                Layout.fillWidth: true
                Layout.alignment: Qt.AlignBottom
                Layout.bottomMargin: 6
            }
            AppButton {
                glyph: "game"
                text: L.g_on ? "Stop game" : "Play pads"
                tip: "Pad game (settings on Play › Pad game): a learned song's drums fall as notes over the light wall; hit them on pads 1 – 4 of the controller (or D F J K). G starts and stops it in fullscreen"
                onClicked: vis.toggle_game()
            }
            AppButton {
                primary: true; glyph: "fullscreen"
                text: L.v_fs ? "Exit fullscreen" : "Fullscreen"
                enabled: !L.v_failed
                onClicked: vis.toggle_fullscreen()
            }
        }
        Segmented {
            label: "Look"
            options: K.looks
            current: S.vis_look
            wrap: true
            Layout.fillWidth: true
            Layout.maximumWidth: implicitWidth
            onPicked: function(key) { vis.pick_look(key) }
        }
        Flow {
            Layout.fillWidth: true
            spacing: 10
            KeyCombo {
                options: K.walls
                value: S.vis_wall
                width: 190
                popup.popupType: Popup.Window          // (an in-window popup would sit behind the picture)
                onChosen: function(key) { vis.set_wall(key) }
                label: "What the light wall plays"
                Accessible.description: ToolTip.text
                ToolTip.visible: (hovered || visualFocus) && !popup.visible
                ToolTip.text: "What the light wall plays. The show: every pattern and the strip's own history, one flowing into the next with the song. Or one pattern only"
                ToolTip.delay: 500
            }
            ComboBox {
                width: 290
                model: L.v_displays
                currentIndex: L.v_display_index
                popup.popupType: Popup.Window
                onActivated: function(index) { vis.pick_display(index) }
                Accessible.name: "Fullscreen display"
                ToolTip.visible: (hovered || visualFocus) && !popup.visible
                ToolTip.text: "Where fullscreen opens"
                ToolTip.delay: 500
            }
            Switch {
                text: "Auto"
                checked: !!S.vis_auto
                onToggled: S.vis_auto = checked
                Accessible.description: ToolTip.text
                ToolTip.visible: hovered || visualFocus
                ToolTip.text: "A look for every song; it changes on drops and big choruses"
                ToolTip.delay: 500
            }
            Switch {
                text: "Titles"
                checked: !!S.vis_titles
                onToggled: S.vis_titles = checked
                Accessible.description: ToolTip.text
                ToolTip.visible: hovered || visualFocus
                ToolTip.text: "Show the song title in fullscreen when a song starts"
                ToolTip.delay: 500
            }
            Switch {
                text: "HDR"
                checked: !!S.vis_hdr
                onToggled: S.vis_hdr = checked
                Accessible.description: ToolTip.text
                ToolTip.visible: hovered || visualFocus
                ToolTip.text: "Brighter-than-white lamps and flashes on displays with HDR turned on"
                ToolTip.delay: 500
            }
        }

        Rectangle {
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.minimumHeight: 192
            radius: 8
            color: Theme.cardFill
            border.width: 1
            border.color: Theme.cardEdge
            WindowContainer {
                anchors { fill: parent; margins: 6 }
                visible: !L.v_failed
                window: vis.window
            }
            ColumnLayout {
                visible: L.v_failed
                anchors.centerIn: parent
                width: parent.width - 80
                spacing: 6
                Head { text: "The visualizer can't run here"; font.pixelSize: Theme.fs(20); Layout.alignment: Qt.AlignHCenter }
                Body {
                    text: L.v_fail_text
                    wrapMode: Text.WordWrap
                    horizontalAlignment: Text.AlignHCenter
                    Layout.fillWidth: true
                }
            }
        }
        Caption {
            text: "Double-click the picture or press F11 for fullscreen  ·  Esc leaves fullscreen  ·  ← → or 1–9, 0 switch looks  ·  W steps through the wall's patterns  ·  A turns Auto on or off"
            elide: Text.ElideRight
            Layout.fillWidth: true
        }
    }
}
