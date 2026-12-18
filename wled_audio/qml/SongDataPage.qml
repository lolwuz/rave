// Browse saved analysis without loading an entire song's event tracks into QML.
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Templates as T

PageView {
    id: page
    spacing: 14
    topSpace: 22
    readonly property var song: library.report
    readonly property bool loaded: !!song.key
    readonly property bool compact: width < Theme.fs(950)
    readonly property var choices: {
        const query = filter.text.trim().toLowerCase()
        return library.songs.filter(s => s.title.toLowerCase().includes(query))
            .map(s => ({ key: s.key, text: s.title + "    ·    " + timeline.stamp(s.seconds) }))
    }
    readonly property var streams: (song.streams || []).map(s => ({
        key: s.key, text: s.text + "    ·    " + s.count, count: s.count
    }))
    property string stream: "sections"
    readonly property int count: (streams.find(s => s.key === stream) || {}).count || 0
    readonly property bool words: ["lyrics", "vocals_text", "meaning"].includes(stream)
    readonly property int pageSize: 8
    property int offset: 0
    property var rows: []
    property string previousKey: ""
    property var measurements: []

    function inspect(time, reload = false) {
        measurements = library.atTime(time)
        const start = count && time > 0 ? Math.max(0, library.locate(stream, time)) : 0
        if (reload || start !== offset) {
            offset = start
            rows = count ? library.events(stream, offset, pageSize) : []
        }
    }
    function chooseStream(key) {
        stream = key
        inspect(timeline.position, true)
    }
    function syncReport() {
        if (previousKey !== song.key) {
            previousKey = song.key || ""
            timeline.position = 0
            contentY = 0
            stream = streams.some(s => s.key === "chords" && s.count) ? "chords" : "sections"
        }
        if (streams.length && !streams.some(s => s.key === stream))
            stream = streams[0].key
        inspect(timeline.position, true)
    }
    function turn(index) {
        offset = Math.max(0, index)
        rows = library.events(stream, offset, pageSize)
        if (rows.length)
            timeline.position = rows[0].start
    }
    onSongChanged: Qt.callLater(syncReport)
    Component.onCompleted: library.refresh()

    RowLayout {
        spacing: 10
        Head { text: "Song data" }
        Caption {
            visible: library.songs.length > 0 && !page.compact
            text: library.songs.length + (library.songs.length === 1 ? " song" : " songs")
        }
        Item { Layout.fillWidth: true }
        AppButton {
            glyph: "sync"; tip: "Refresh songs"
            enabled: !library.busy
            onClicked: library.refresh()
        }
        AppButton {
            primary: true
            glyph: "music"; text: "Import audio"
            enabled: !library.busy
            onClicked: library.importAudio()
        }
    }

    RowLayout {
        visible: library.songs.length > 0
        spacing: 8
        TextField {
            id: filter
            Layout.preferredWidth: page.compact ? 130 : 185
            placeholderText: "Filter songs"
            Accessible.name: placeholderText
            selectByMouse: true
            Keys.onEscapePressed: clear()
            onAccepted: if (page.choices.length && !library.busy) library.selectSong(page.choices[0].key)
        }
        KeyCombo {
            id: songPicker
            label: "Song"
            Layout.fillWidth: true
            Layout.minimumWidth: 100
            options: page.choices
            fallback: -1
            value: page.song.key
            displayText: currentIndex >= 0 ? currentText : options.length ? "Select a song" : "No matches"
            enabled: options.length > 0 && !library.busy
            onChosen: key => library.selectSong(key)
            delegate: ItemDelegate {
                required property int index
                width: ListView.view.width
                text: songPicker.textAt(index)
                highlighted: songPicker.highlightedIndex === index
                contentItem: Body {
                    text: parent.text
                    elide: Text.ElideRight
                    verticalAlignment: Text.AlignVCenter
                }
            }
        }
        AppButton {
            text: page.compact ? "" : "Import lyrics"
            glyph: "font"; tip: "Import TXT or LRC for this song, replacing any previous lyrics import"
            enabled: page.loaded && !library.busy
            onClicked: {
                library.importLyrics()
                if (library.busy)
                    page.chooseStream("lyrics")
            }
        }
        AppButton {
            glyph: "download"; text: page.compact ? "" : "Export JSON"
            tip: "Export song data as JSON"
            enabled: page.loaded && !library.busy
            onClicked: library.exportData()
        }
    }

    RowLayout {
        visible: library.busy || library.status !== ""
        BusyIndicator { running: library.busy; visible: running; implicitWidth: 22; implicitHeight: 22 }
        Caption {
            text: library.status || "Loading song data…"
            Layout.fillWidth: true; wrapMode: Text.Wrap
        }
    }

    Card {
        visible: !page.loaded && !library.busy
        spacing: 10
        Glyph {
            Layout.alignment: Qt.AlignHCenter; Layout.topMargin: 20
            name: "library"; font.pixelSize: 32; color: Theme.accent
        }
        Head {
            Layout.alignment: Qt.AlignHCenter
            text: library.songs.length ? "Select a song" : "Your song library is empty"
            font.pixelSize: Theme.fs(21)
        }
        Body {
            Layout.fillWidth: true; Layout.bottomMargin: 20
            wrapMode: Text.Wrap; horizontalAlignment: Text.AlignHCenter
            color: Theme.text2
            text: "Import an audio file or play a song from the beginning to explore its arrangement, notes, vocals and rhythm."
        }
    }

    Card {
        visible: page.loaded
        spacing: 8
        RowLayout {
            spacing: 12
            Head {
                text: page.song.title || ""
                font.pixelSize: Theme.fs(23)
                Layout.fillWidth: true; wrapMode: Text.Wrap
            }
            Pill {
                text: page.song.stage || ""
                status: text === "Ready" ? "sync" : text === "Partial results" ? "seeking" : "idle"
                Layout.maximumWidth: page.width * 0.32
            }
        }
        RowLayout {
            spacing: 14
            Num {
                color: Theme.accent
                text: [page.song.bpm ? Number(page.song.bpm.toFixed(1)) + " BPM" : "",
                       page.song.meter ? page.song.meter + " beats/bar" : "",
                       page.song.genre].filter(Boolean).join("   ·   ")
                wrapMode: Text.Wrap
                Layout.maximumWidth: page.width * 0.45
            }
            Body {
                color: Theme.text2
                text: page.song.summary || ""
                Layout.fillWidth: true; wrapMode: Text.Wrap
            }
            AppButton {
                visible: !!page.song.canPrepareHooks && !!S.prelearn_full && !!S.learn_songs
                enabled: !library.busy
                glyph: "music"; text: "Prepare hooks"
                tip: "Fetch and verify this song for Play Along. Only the notes are saved."
                onClicked: library.prepareHooks()
            }
        }
        SongTimeline {
            id: timeline
            visible: seconds > 0
            Layout.topMargin: 8
            seconds: page.song.seconds || 0
            intensity: page.song.intensity || []
            sections: page.song.sections || []
            onInspected: time => page.inspect(time)
            onPositionChanged: page.measurements = library.atTime(position)
        }
        GridLayout {
            visible: page.measurements.length > 0
            Layout.fillWidth: true
            Layout.topMargin: 5
            columns: page.compact ? 3 : 6
            columnSpacing: 6
            rowSpacing: 6
            Repeater {
                model: page.measurements
                delegate: T.AbstractButton {
                    required property var modelData
                    id: metric
                    Layout.fillWidth: true
                    Layout.preferredWidth: 1
                    padding: 10
                    implicitHeight: contentItem.implicitHeight + 20
                    hoverEnabled: true
                    focusPolicy: Qt.StrongFocus
                    Accessible.name: modelData.title + " " + modelData.label
                    onClicked: page.chooseStream(modelData.key)
                    Keys.onReturnPressed: clicked()
                    background: Rectangle {
                        radius: 6
                        color: page.stream === metric.modelData.key ? Theme.glow(0.13)
                                                                    : metric.hovered ? Theme.hover : Theme.ink(0.035)
                        FocusRing { target: metric }
                    }
                    contentItem: ColumnLayout {
                        spacing: 5
                        Eyebrow { text: metric.modelData.title; Layout.fillWidth: true; elide: Text.ElideRight }
                        Strong {
                            text: metric.modelData.label
                            color: page.stream === metric.modelData.key ? Theme.accent : Theme.text
                            Layout.fillWidth: true; elide: Text.ElideRight
                            ToolTip.visible: truncated && metric.hovered
                            ToolTip.text: text
                        }
                    }
                }
            }
        }
        Caption {
            visible: page.song.stage === "Replay to analyze"
            text: "Play the song again from the beginning to add detailed analysis to this older map."
            wrapMode: Text.Wrap; Layout.fillWidth: true
        }
        Caption {
            text: page.song.errors || ""
            visible: text !== ""
            wrapMode: Text.Wrap; Layout.fillWidth: true
        }
    }

    Card {
        visible: page.loaded
        spacing: 6
        RowLayout {
            spacing: 8
            Eyebrow { text: "Events"; visible: !page.compact }
            KeyCombo {
                Layout.preferredWidth: Theme.fs(245)
                label: "Event type"
                options: page.streams
                value: page.stream
                onChosen: key => page.chooseStream(key)
            }
            Item { Layout.fillWidth: true }
            Num {
                visible: page.count > 0
                text: (page.offset + 1) + "–" + (page.offset + page.rows.length) + " of " + page.count
            }
            AppButton {
                glyph: "back"; tip: "Previous events"
                enabled: page.offset > 0
                onClicked: page.turn(page.offset - page.pageSize)
            }
            AppButton {
                glyph: "forward"; tip: "Next events"
                enabled: page.offset + page.rows.length < page.count
                onClicked: page.turn(page.offset + page.pageSize)
            }
        }
        Caption {
            visible: text !== ""
            text: {
                if (page.words)
                    return page.song.lyricsStatus || ""
                if (page.stream === "stem_levels")
                    return page.song.stemMethod || ""
                if (page.stream === "chords")
                    return page.song.chordMethod || ""
                if (page.stream === "voices")
                    return page.song.voiceMethod || ""
                if (page.stream === "solos")
                    return page.song.soloMethod || ""
                if (page.stream === "instruments")
                    return page.song.instrumentMethod || ""
                return ""
            }
            wrapMode: Text.Wrap; Layout.fillWidth: true
        }
        Body {
            visible: !page.rows.length
            color: Theme.text2
            text: "No events of this type are saved for this song."
            Layout.topMargin: 8; Layout.fillWidth: true; wrapMode: Text.Wrap
        }
        Repeater {
            model: page.rows
            delegate: T.AbstractButton {
                id: eventRow
                required property var modelData
                required property int index
                Layout.fillWidth: true
                implicitHeight: contentItem.implicitHeight + 16
                padding: 8
                focusPolicy: Qt.StrongFocus
                hoverEnabled: true
                onClicked: timeline.position = modelData.start
                Keys.onReturnPressed: clicked()
                readonly property bool selected: timeline.position === modelData.start ||
                    (timeline.position > modelData.start && timeline.position < modelData.end)
                Accessible.name: span.text + " " + modelData.label + " " + confidence.text
                Accessible.description: modelData.detail
                background: Rectangle {
                    radius: 6
                    color: eventRow.selected ? Theme.glow(0.10) : eventRow.hovered ? Theme.hover : Theme.ink(0.018)
                    FocusRing { target: eventRow }
                }
                contentItem: RowLayout {
                    spacing: 14
                    Num {
                        id: span
                        Layout.alignment: Qt.AlignTop
                        Layout.topMargin: 2
                        color: eventRow.selected ? Theme.accent : Theme.text2
                        text: timeline.stamp(eventRow.modelData.start, true)
                            + (page.compact ? "\n" : " – ") + timeline.stamp(eventRow.modelData.end, true)
                    }
                    ColumnLayout {
                        spacing: 3
                        Layout.fillWidth: true
                        Strong {
                            text: eventRow.modelData.label
                            font.pixelSize: Theme.fs(page.words ? 16 : 14)
                            Layout.fillWidth: true; wrapMode: Text.Wrap
                        }
                        Caption {
                            text: eventRow.modelData.detail
                            visible: text !== ""
                            Layout.fillWidth: true; wrapMode: Text.Wrap
                        }
                    }
                    Num {
                        id: confidence
                        Layout.alignment: Qt.AlignTop
                        Layout.topMargin: 2
                        color: Theme.text2
                        text: eventRow.modelData.confidence < 0 ? "" : Theme.fmt("pct", eventRow.modelData.confidence)
                    }
                }
            }
        }
        Caption {
            Layout.fillWidth: true; wrapMode: Text.Wrap; Layout.topMargin: 4
            text: "Times are relative to the recording. Analysis is estimated. Percentages show confidence where available."
        }
    }

    SettingCard {
        visible: !!page.song.savedStems
        glyph: "music"; title: "Saved stems"
        content: page.song.stemMethod || ""
        AppButton { text: "Open folder"; onClicked: library.openStems() }
    }
    SwitchCard {
        key: "keep_stems"; glyph: "library"; title: "Keep FLAC stems"
        content: "Save vocals, bass, drums and other audio separately for future imports and live playback. RAVE uses HDemucs when available or an approximate spectral split."
    }
}
