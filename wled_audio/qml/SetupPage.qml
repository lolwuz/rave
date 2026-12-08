// Setup: what RAVE plays on and listens to, mostly set once. Strips and audio, the screen for
// ambient light, and the lights in the PC and around the house.
import QtQuick

TabPage {
    key: "setup"
    title: "Setup"
    tabs: [{ key: "devices", text: "Strips & audio", file: "DevicesPage.qml" },
           { key: "screen", text: "Screen", file: "ScreenPage.qml" },
           { key: "house", text: "PC & house lights", file: "HousePage.qml" }]
}
