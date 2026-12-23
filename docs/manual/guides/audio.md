# Audio

> Behaviour: SHAG's `src/engine/AudioManager.ts` (music, playlists, the `s_*` cvars) and `src/engine/audio` (`AudioV2Sfx.ts`, `LoopOverlap.ts`, `RetroSfx.ts`, `RetroAmbience.ts`, `music/MusicDirector.ts`). Sound names, channels, attenuation presets, voice limits and fades are the same.

Source: `crates/shagger/src/audio/`.

SHAG plays effects through Babylon's AudioV2 on Web Audio, and music in an `<audio>` element. SHAGGER replaces both with its own mixer on a cpal output stream (RUST.md 9 and 22).

```text
AudioV2Sfx ── commands ──> lock-free queue ──> audio thread: Mixer ──> sound card
MusicPlayer ── decoded MP3 through a ring buffer ──┘
```

## Effects: `AudioV2Sfx`

`audio_v2_sfx::AudioV2Sfx` is the port of `AudioV2Sfx.ts`.

```rust
use shagger::audio::audio_v2_sfx::{AudioV2Sfx, SfxPlayOptions};

let mut sfx = AudioV2Sfx::open_device_or_wait();
sfx.preload(["sounds/weapons/rocket_fire"], |path| pk3.get_file(path));
sfx.play_2d("sounds/weapons/rocket_fire", &SfxPlayOptions::default());

// Once a frame:
sfx.set_listener(position, look, up);
sfx.maintain();
```

- **Loading.** The browser decodes on first use. Here `preload` decodes up front from whatever the caller fetches with, trying `.ogg`, `.wav` and `.mp3` when a path has no extension, and `play_*` plays only what is loaded, as SHAG does for its preloaded combat bank. There is no unlock, epoch or async loading to track.
- **Playing.** `play_2d`, `play_3d`, `play_loop_3d` and `play_loop_shaped` take `SfxPlayOptions`: volume, a 2D sound's `max_instances` (8 when absent), the `SfxChannel` (`Effects`, `Players`, `Hits`, `Announcer`), an attenuation preset, and a slot in which a new sound cuts the last.
- **The device.** `open_device_or_wait` plays silence until a sound card appears; `maintain` looks for one every two seconds and replaces a device that died (unplugged, or the sound server gone).
- **Offline.** `AudioV2Sfx::offline(rate)` mixes without a device, and `render(out)` pulls samples from it: for tests, the parity harness and writing a match's sound to a file.

## The mixer

`audio::mixer` does what Babylon's AudioV2 graph and Web Audio do for SHAG's sounds, in one render function that runs on the audio thread or offline. An sfx bus with four channels and a music bus feed the output. As in Web Audio:

- every gain change ramps linearly over 10 ms (Babylon's `parameterRampDuration`);
- spatial gains are worked out once per 128-frame render quantum;
- `audio::spatial` is the `PannerNode` model SHAG's spatial sounds use, written from the W3C Web Audio specification: the inverse distance model and equal-power panning.

The voice rules are RUST.md 22.5's: at most 48 spatial one-shots, cutting the one closest to its end; a new sound in a slot cuts the last; a 2D sound group keeps at most `max_instances`, stopping the oldest.

After construction the mixer does not allocate. `audio::device::DeviceOutput` gives the audio thread its commands through a lock-free queue (`rtrb`), so the thread never blocks, allocates or frees. The listener moves every frame, so it is not queued: the newest one waits in a slot the callback takes when it can.

### Rooms, walls and placed streams

SHAG has none of this; a game that does not ask for it gets the mix above, sample for sample.

- **`VoiceTone`** goes with a voice (`play_toned`, `play_stream_at`, `set_voice_tone`): a `cutoff` for what a wall or a shut door leaves (12 dB per octave), a `send` to the room's echo, and a `spread` that widens a placed sound until it is all round. Changes ramp over 50 ms.
- **`Room`** (`set_room`) is the echo of the place the listener is in: how loud, how long until it has faded by 60 dB, and over which pitch it goes dull. One feedback delay network (`audio::reverb`) serves every voice; walking into another room glides over a quarter of a second. It rests when nothing sends to it.
- **`play_stream_at`** plays a stream on any bus and from a place, for speech and for music from a loudspeaker. Up to 16 streams play at once.
- **`set_limiter`** turns the mix down at once where it would clip and back up over a quarter of a second.

The mixer knows no walls: the game decides what is between a sound and the listener, and sets its volume and cutoff.

## Decoding

`audio::decode` decodes Ogg Vorbis through `lewton` and reads WAV (PCM and float) itself. RUST.md 22.7 named symphonia, which is MPL-2.0; lewton is MIT or Apache-2.0, and the packages hold only Vorbis and WAV. Resampling to the mixer's rate is linear for now, where browsers use a windowed sinc.

`audio::loop_overlap` ports `LoopOverlap.ts`: a loop that crossfades its own tail into its head so it repeats without a click, with an attack played once in front.

## Music

`audio::music::MusicPlayer` ports `AudioManager.ts`'s playlists: `start_playlist`, `switch_playlist`, `stop_playlist`, fades, volume, enabling and per-playlist muting. Tracks are MP3s decoded with `rmp3` and streamed into the music bus through a ring buffer. On a sound card a thread decodes ahead; offline, `update` decodes on the caller's thread, so a render to a file is the same every run.

Fades step the volume by 0.02 every 50 ms, as the TypeScript's `setInterval`s do, counted from `update`'s `dt`. A track that cannot be found or decoded is skipped.

## Generated sound

SHAG's research modules make some sounds in code with the Web Audio API instead of playing recordings: `RetroSfx.ts` (a falling hum, a noise burst, a click, a whistle, a cranked siren, a horn) and `RetroAmbience.ts` (a city's wind, rain, hum, birds, crickets, far-off sounds, bells and sirens, and placed generators, fires and water summed per kind). SHAGGER runs the same code on a small Web Audio stand-in, `audio::synth`:

| Web Audio | `audio::synth` |
| --- | --- |
| `OscillatorNode` (sine, square, sawtooth, triangle; frequency, detune) | `AudioContext::create_oscillator`; band-limited wave tables built as Chromium builds them (`periodic_wave`) |
| `BiquadFilterNode` (every type; frequency, detune, Q, gain) | `create_biquad_filter`; the specification's coefficients, worked out per frame while a param moves |
| `GainNode`, `StereoPannerNode` (equal power), `WaveShaperNode` (no oversampling) | `create_gain`, `create_stereo_panner`, `create_wave_shaper` |
| `AudioBufferSourceNode` (loop, playbackRate, detune) | `create_buffer_source`; linear interpolation, a buffer at another rate resampled as it plays |
| `AudioParam` (`value`, `setValueAtTime`, `linearRampToValueAtTime`, `exponentialRampToValueAtTime`, `setTargetAtTime`, a node connected into it) | `audio_param` |

The graph renders in 128-frame quanta into interleaved stereo, pulling each node once per quantum as Web Audio does: a node nobody pulls does not run, and the nodes driving a param run only while its node works the param out (an LFO on an oscillator that has not started does not advance). Nodes are handles; where JavaScript drops a node, the port calls `release`, and the node goes once it can make no more sound. A few of Chromium's habits are kept so the sound matches a browser's: an event or start lands on the frame `ceil(time × rate)` after rounding to 1/1024 frame, an oscillator started between frames begins that far into its wave (except in the context's first quantum), and an oscillator started inside a quantum reads that quantum's frequency from its first frame on.

```rust
use shagger::audio::retro_ambience::{AmbienceStatePatch, RetroAmbience, SpotKind};
use shagger::audio::synth::synth_stream::{DEFAULT_AHEAD_FRAMES, SynthOutput};

let mut output = SynthOutput::open(None, DEFAULT_AHEAD_FRAMES)?;
let mut ambience = RetroAmbience::new(output.sample_rate() as f32, Box::new(random));
ambience.start();
ambience.add_spot(SpotKind::Fire, x, y, z);

// Once a frame:
ambience.set(AmbienceStatePatch { hour: Some(Some(hour)), rain: Some(rain), ..Default::default() });
ambience.set_listener(x, y, z, right_x, right_z, scale);
ambience.advance(dt); // SHAG's setInterval(tick, 100)
output.pump(|quantum| ambience.render_quantum(quantum));
```

- **Output.** In SHAG each generated sound owns an `AudioContext` apart from Babylon's, so neither `s_sfxvolume` nor the music volume touches it (the game passes its loudness in: `set_retro_sfx_level`, the ambience's `volume`). `synth_stream::SynthOutput` is that: a second `DeviceOutput` whose mixer plays only a ring buffer that `pump` keeps a little ahead (2048 frames by default). To share the main mixer instead, give `SynthStream::new`'s consumer to `AudioV2Sfx::play_stream`; it then plays on the music bus, as the mixer has no bus for generated streams.
- **Time.** `currentTime` is the render position, ahead of what is heard by the ring's fill, as a browser's is ahead by its output latency.
- **Randomness.** `RetroSfx::new` and `RetroAmbience::new` take `Math.random`. `RetroSfx` is one value a game owns, where SHAG shares a module-level context.
- **Proof.** Every Web Audio call the two modules make is checked bit for bit against SHAG's code on a recording fake (`retro_audio.mjs`), and the sound against Chromium's `OfflineAudioContext` within tolerances (`web_audio.mjs`); see [Golden vectors](../tools/golden-vectors.md).

## Choosing music: `MusicDirector`

`audio::music::music_director` ports `MusicDirector.ts`: a catalog of tracks tagged by mood (named songs and generators of numbered songs with generated titles), playlists that draw tracks by mood, style and city, and ordered rules that pick a playlist from the view, city, zone, hour, mission and place. `MusicDirector::next` shuffles from the playlist that fits, never the same song twice in a row and not again until most of the list has played. `MusicCatalog::from_json` reads a catalog as the game writes it. The songs play from their shipped MP3s through `MusicPlayer`; SHAG's composer, renderer and worker (the browser's fallback when no MP3 ships) are not ported.

## Cvars

`audio_cvars::register_audio_cvars` registers the cvar half of `AudioManager.ts`: `s_volume` and `s_musicenabled` for the music, `s_sfxvolume` and `s_sfxenabled` for the effects, and the channel shares `cg_volume_effects`, `cg_volume_players`, `cg_volume_hitsound` and `cg_volume_announcer`. The browser applies each in its `onChange`. Here the game calls `apply_audio_cvars(cvars, sfx, music, fetch)` when the registry's `serial` changed.
