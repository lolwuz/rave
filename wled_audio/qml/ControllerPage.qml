// Play › Controller: a picture of the MIDI controller that says what every pad, knob, wheel and key
// does, lights up as you play, and lets you change it.
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import Rave

PageView {
    spacing: 14

    // status and set-up
    RowLayout {
        spacing: 10
        Body { text: L.c_status; textFormat: Text.RichText; elide: Text.ElideRight; Layout.fillWidth: true }
        Segmented {
            label: "Pad bank"
            options: [{ key: "0", text: "Bank A" }, { key: "1", text: "Bank B" }]
            current: String(L.c_bank)
            onPicked: function(key) { ctl.setBank(parseInt(key)) }
        }
        AppButton {
            text: L.c_setup_text
            tip: "Press every pad and turn every knob once, in order, so RAVE knows which is which"
            onClicked: ctl.setup()
        }
        AppButton {
            text: "Reset"
            tip: "Back to the standard layout and jobs; knobs back to neutral"
            onClicked: ctl.reset()
        }
        Switch { checked: !!S.midi; onToggled: S.midi = checked; Accessible.name: "MIDI controller" }
        Caption { text: S.midi ? "On" : "Off"; Accessible.ignored: true }
    }
    Caption { text: L.c_hint; wrapMode: Text.WordWrap; Layout.fillWidth: true }

    ControllerView {
        id: view
        Layout.fillWidth: true
        Layout.preferredHeight: Math.max(330, Math.min(520, width * 0.452))
    }

    // the picked control
    Card {
        RowLayout {
            spacing: 12
            ColumnLayout {
                spacing: 4
                Layout.fillWidth: true
                Head { text: L.c_sel_title; font.pixelSize: Theme.fs(15) }
                Body { text: L.c_sel_text; wrapMode: Text.WordWrap; Layout.fillWidth: true }
            }
            ComboBox {
                implicitWidth: 200
                visible: L.c_jobs.length > 0
                model: L.c_jobs
                currentIndex: L.c_job_index
                onActivated: function(index) { ctl.setJob(index) }
                Accessible.name: "Job of " + L.c_sel_title
                popup.onVisibleChanged: ctl.setComboOpen(popup.visible)
            }
            AppButton {
                visible: L.c_learnable
                text: L.c_learn_text
                tip: "Then press the pad or turn the knob on the controller that should do this"
                onClicked: ctl.learnOne()
            }
        }
    }

    // recording
    Card {
        title: "Record your hits into the song"
        RowLayout {
            spacing: 12
            AppButton { primary: true; text: L.c_rec_btn; onClicked: ctl.toggleRecording() }
            Body { text: L.c_rec_text; wrapMode: Text.WordWrap; Layout.fillWidth: true }
            AppButton { text: "Clear this song's hits"; enabled: L.c_clear_enabled; onClicked: ctl.clearHits() }
            Switch { text: "Play back"; checked: L.c_play; onToggled: ctl.setPlay(checked) }
        }
    }

    // everything written out (long: folded)
    Fold {
        title: "What everything does"
        boxed: true
        Body { text: L.c_ref; textFormat: Text.RichText; wrapMode: Text.WordWrap; Layout.fillWidth: true }
    }
}
