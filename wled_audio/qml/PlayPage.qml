// Play: the MIDI controller and the pad game, two tabs of one page (both are played on the pads).
import QtQuick

TabPage {
    key: "play"
    title: "Play"
    tabs: [{ key: "controller", text: "Controller", file: "ControllerPage.qml" },
           { key: "game", text: "Pad game", file: "GamePage.qml" }]
}
