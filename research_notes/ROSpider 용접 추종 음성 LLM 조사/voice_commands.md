# Voice command input for a mobile robot on Jetson Orin Nano 8GB (ROS 2 Humble, Korean + English), as of November 2026

Reading notes for the report writer:
- Every item under "Cited Findings" was seen in a fetched page or a search result during this research session (2026-11-14). Where the evidence was only a search-result summary and not the page itself, it is marked "(search summary only)".
- Many figures are self-reported by model authors or vendors. They are flagged as such.
- Real-time factors (RTF) that I computed myself from published timings are listed under "Inferences", not as cited facts.
- Things I believe from background knowledge but could not confirm in this session are listed under "Gaps" as unverified.

## 1. The iFLYTEK 6-mic circular array used by Hiwonder (`xf_mic_asr_offline`)

### Takeaway
The array gives a wake word, a sound-source angle (0 to 360 degrees) and offline command-word recognition through iFLYTEK's Linux MSC SDK, but only Chinese and English are documented, and the offline resource needs an iFLYTEK APPID that is free for 90 days and restricted by account region. No source found says Korean is supported, so Korean must come from a separate ASR engine fed by the array's audio (the array is a plug-and-play USB audio class device).

### Cited Findings
- The Hiwonder ROSpider "9. Voice Control Course" chapter says the system processes audio "for sound source localization, noise reduction, and speech recognition" to obtain the command and the sound-source angle. Beamforming is not mentioned by name. — [Hiwonder ROSpider wiki, ch. 9](https://wiki.hiwonder.com/projects/ROSpider/en/jetson-nano-version/docs/9_Voice_Control_Course.html)
- Chapter sections: 9.1 Voice Device Installation; 9.2 Switching Wake Words; 9.3 6-Microphone Array Configuration (Must Read), with 9.3.1 Apply for Offline Speech Recognition Resources and App ID and 9.3.2 Replacing Offline Voice Resources and ID; 9.4 Voice-Controlled Robot Movement. — [Hiwonder ROSpider wiki, ch. 9](https://wiki.hiwonder.com/projects/ROSpider/en/jetson-nano-version/docs/9_Voice_Control_Course.html)
- The SDK is iFLYTEK Open Platform (xfyun.cn) "Offline command word recognition SDK", downloaded as "Linux MSC". The resource file is `common.jet`, taken from `bin/msc/res/asr` of the downloaded SDK folder and copied to `ros2_ws/src/xf_mic_asr_offline/config/msc/res/asr/common.jet`. The APPID is entered in `ros2_ws/src/xf_mic_asr_offline/launch/mic_init.launch.py`. — [Hiwonder ROSpider wiki, ch. 9](https://wiki.hiwonder.com/projects/ROSpider/en/jetson-nano-version/docs/9_Voice_Control_Course.html)
- Licence limits stated by Hiwonder: each iFLYTEK app is free for 90 days, after which a paid plan is needed; up to five apps per account. — [Hiwonder ROSpider wiki, ch. 9](https://wiki.hiwonder.com/projects/ROSpider/en/jetson-nano-version/docs/9_Voice_Control_Course.html)
- Region restriction: "The offline speech package is only available to accounts registered in supported regions." The supported regions are not listed. — [Hiwonder ROSpider wiki, ch. 9](https://wiki.hiwonder.com/projects/ROSpider/en/jetson-nano-version/docs/9_Voice_Control_Course.html)
- Languages: Chinese and English, English default. The node reads `os.environ['ASR_LANGUAGE']` and checks for `'Chinese'`, otherwise English. For the 6-mic array the language is changed with the desktop "Tool" application (Save, Apply, Quit, then restart). Korean is not mentioned. — [Hiwonder ROSpider wiki, ch. 9](https://wiki.hiwonder.com/projects/ROSpider/en/jetson-nano-version/docs/9_Voice_Control_Course.html)
- Default English wake word is "Hello Hiwonder"; the robot answers "I'm here". English command words: go forward, go backward, turn left, turn right, move left, move right, dance, come here. Status tokens in code: `wake-up-success`, `Sleep`, `Fail-5-times`, `Fail-10-times`. — [Hiwonder ROSpider wiki, ch. 9](https://wiki.hiwonder.com/projects/ROSpider/en/jetson-nano-version/docs/9_Voice_Control_Course.html)
- ROS 2 interface: launch `ros2 launch xf_mic_asr_offline voice_control_move.launch.py` (includes `controller.launch.py`, `lidar.launch.py`, `mic_init.launch.py`); node script `voice_control_move.py`; subscribes `/asr_node/voice_words` (String) and `/awake_node/angle` (Int32); publishes `/controller/cmd_vel` (Twist) and `/ros_robot_controller/set_buzzer`; service client `/asr_node/init_finish` (Trigger). The auto-start service is stopped first with `~/.stop_ros.sh`. — [Hiwonder ROSpider wiki, ch. 9](https://wiki.hiwonder.com/projects/ROSpider/en/jetson-nano-version/docs/9_Voice_Control_Course.html)
- Hiwonder's accessory page for the iFLYTEK far-field array lists a 10 m pick-up range, offline recognition and 360 degree sound-source localisation, and states the audio output is compatible with the universal UAC (USB Audio Class) protocol, plug and play. (search summary only) — [Hiwonder far-field microphone array module](https://hiwonder.com/products/far-field-microphone-array-module)
- A third-party guide for the same iFLYTEK ring array family (M260C) describes six analogue microphones in a circle with a built-in iFLYTEK voice algorithm, an angle output from 0 to 360 degrees, and a `/dev/wheeltec_mic` device node. This is another vendor's board-support page, not Hiwonder's. (search summary only) — [SpacemiT, circle mic sound location](https://bianbu.spacemit.com/en/brdk/Robot_development/6.4_Robot_Algorithm_Library/6.4.9_circle_mic_sound_location)
- iFLYTEK's wake-word service rule (general platform rule, not specific to this array): up to 8 wake words, each 4 to 6 Chinese characters or at most 2 English words, and Chinese and English cannot be configured together. (search summary only) — [iFLYTEK docs mirror](https://apifox.com/apidoc/docs-site/3774108/doc-3421766)

### Inferences
- Because the documented languages are only Chinese and English, and iFLYTEK's wake-word rule is written in terms of Chinese characters or English words, Korean wake words and Korean command words should be assumed unsupported on the array's own firmware and offline SDK.
- The practical role of the array in a Korean design is therefore (a) a USB microphone, and (b) a source of the wake angle on `/awake_node/angle`. The 90-day APPID limit and the region restriction make the iFLYTEK offline recogniser a weak dependency for a long-lived project even for English.
- Since the on-board wake word is tied to the iFLYTEK language set, a Korean wake word would need a host-side wake-word engine, which loses the automatic link between wake word and direction of arrival unless the angle is still published without the on-board wake word firing (unknown).

### Gaps
- The wiki page found is under the path `jetson-nano-version`. I did not find a separate Jetson Orin Nano version of the ROSpider voice chapter; the `docs.hiwonder.com` mirror was not checked.
- No source describing the array's ALSA channel layout (how many channels, sample rate, whether a channel carries beamformed or noise-reduced audio versus raw microphones) was found. This has to be measured on the robot, read-only, with `arecord -l` and `arecord --dump-hw-params`.
- The serial protocol (baud rate, frame format, how the wake angle is delivered) was not found in any public document. The `xf_mic_asr_offline` driver source on the robot is the place to read it.
- `.bnf` grammar file locations for the command words are not stated in the chapter.
- Whether the array publishes a direction angle without its own wake word being triggered is not documented.
- iFLYTEK's official language list for the Linux offline command-word SDK was not retrieved; "Korean is unsupported" rests on absence of evidence, not on an explicit statement.

## 2. Offline wake-word engines: licences, custom words, Korean

### Takeaway
There is no ready-made, permissively licensed Korean wake-word model among the surveyed engines. openWakeWord (Apache-2.0 code, custom training supported, Korean demonstrated in a 2025 paper) is the most workable route, while Porcupine has a Korean model but lost its free tier on 30 June 2026 and is now enterprise priced.

### Cited Findings
- openWakeWord: the code is Apache-2.0, but the official pre-trained phrase models are CC BY-NC-SA 4.0 (non-commercial, share-alike). (search summary only) — [openWakeWord models on Hugging Face](https://huggingface.co/davidscripka/openwakeword)
- openWakeWord custom training works by generating synthetic clips of the target phrase and training a small model on top of a frozen shared feature extractor. (search summary only) — [openWakeWord models on Hugging Face](https://huggingface.co/davidscripka/openwakeword)
- A January 2025 arXiv paper trains wake words for non-English languages, in particular Korean, using an openWakeWord-based implementation. (search summary only; I did not read the paper's accuracy figures) — [arXiv 2501.12194](https://arxiv.org/abs/2501.12194)
- One community training pipeline warns that models trained with the ACAV100M negative data inherit a CC BY-NC-SA 4.0 non-commercial restriction. (search summary only) — [openWakeWord project summary](https://www.sourcepulse.org/projects/2396543)
- Porcupine (Picovoice): Picovoice confirmed that Free Tier AccessKeys stop working after 30 June 2026 and that no non-commercial tier is planned; the company says it is focusing on enterprise deployments. (community report of a vendor statement) — [Home Assistant community thread](https://community.home-assistant.io/t/fyi-picovoice-confirmed-free-tier-accesskeys-will-stop-working-after-june-30-2026/1012744)
- Picovoice pricing reported by a third-party blog dated 11 November 2026: Foundation 6,000 USD per year, Enterprise 30,000 USD per year. Not confirmed against Picovoice's own page. — [Activepieces blog](https://www.activepieces.com/blog/picovoice-pricing-2026-free-foundation-enterprise)
- Picovoice publishes a Korean Porcupine library, `Porcupine_KO`, with a release dated 2026-01-15; the library wrapper is listed as Apache-2.0. (search summary only) — [Arduino library index](https://www.arduinolibraries.info/libraries/porcupine_ko)
- Sherpa-ONNX keyword spotting: three pre-trained models are listed, Chinese+English (`sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20`, encoder 12 MB fp32 or 4.4 MB int8), Chinese only (WenetSpeech), and English only (GigaSpeech). No Korean model. Keywords are open-vocabulary: written as text and converted with `sherpa-onnx-cli text2token`; no retraining needed. Chunk-8 gives 160 ms latency and chunk-16 gives 320 ms. — [sherpa-onnx KWS pretrained models](https://k2-fsa.github.io/sherpa/onnx/kws/pretrained_models/index.html)
- microWakeWord is a TensorFlow-based training framework that uses synthetic sample generation and targets microcontrollers; the `esphome/micro-wake-word-models` repository is listed as Apache-2.0. (search summary only) — [ESPHome micro_wake_word](https://esphome.io/components/micro_wake_word.html)
- One user report says open-source wake-word options are solid for English but gave poor results for a Chinese wake word. Anecdote, one user. — [Home Assistant community thread](https://community.home-assistant.io/t/custom-non-english-wake-words-for-home-assistant-93-recall-fully-offline-onnx-100-kb/1021320)

### Inferences
- For a Korean wake word, the realistic choices are: train an openWakeWord head on Korean synthetic speech (checking the licence of every dataset used), or avoid a dedicated wake-word model and instead run VAD plus a small streaming Korean ASR and match the wake phrase in text.
- An English wake word is the cheapest path: sherpa-onnx KWS accepts any English phrase as text with no training, and the iFLYTEK array already provides "Hello Hiwonder" with a direction angle.
- Porcupine should be treated as unavailable for a research robot unless there is a budget of thousands of dollars per year.

### Gaps
- Snowboy forks: nothing was retrieved in this session. Unverified recollection: the original project was discontinued in 2020 and community forks are unmaintained; do not rely on this without checking.
- The licence of the openWakeWord shared feature-extractor models (as opposed to the phrase models) was not confirmed from a primary source. One third-party project claims Apache-2.0 upstream copies exist.
- The licence of the microWakeWord training library itself (OHF-Voice/micro-wake-word) was not confirmed.
- No measured false-accept or false-reject rates for any Korean wake word were found.
- No licence statement was found on the sherpa-onnx KWS model page.

## 3. Offline ASR on Jetson Orin Nano 8GB

### Takeaway
Published Orin Nano measurements exist only for English Whisper tiny/base (well under 1 s for 20 s of audio at roughly 400 to 670 MB), and one community figure for faster-whisper small (about 3 s per 20 s). For Korean, the best documented small-footprint option is a streaming Zipformer in sherpa-onnx with 7.5 to 8.3% CER on KsponSpeech (author-reported), while zero-shot Whisper large-v3 is reported at about 17% CER on the same corpus and Whisper medium has been reported to run out of memory on the 8 GB board.

### Cited Findings
Whisper family on Orin Nano:
- NVIDIA-AI-IOT `whisper_trt` README benchmark, Jetson Orin Nano, 20 s of speech: tiny.en, openai-whisper 1.74 s / 569 MB; tiny.en, faster-whisper 0.85 s / 404 MB; tiny.en, whisper_trt 0.64 s / 488 MB; base.en, openai-whisper 2.55 s / 666 MB; base.en, whisper_trt 0.86 s / 439 MB; base.en with faster-whisper listed as unavailable. — [NVIDIA-AI-IOT/whisper_trt](https://github.com/NVIDIA-AI-IOT/whisper_trt)
- The `whisper_trt` README shows only `tiny.en` and `base.en` (English-only variants) and includes a live microphone transcription example with voice activity detection. It does not state multilingual support, the licence name, or a JetPack requirement on the page. — [NVIDIA-AI-IOT/whisper_trt](https://github.com/NVIDIA-AI-IOT/whisper_trt)
- The Speaches (faster-whisper based) Jetson image states faster-whisper-small takes about 3 seconds to transcribe 20 seconds of audio on an Orin Nano and requires JetPack 6.x (L4T r36.4). Community image, not NVIDIA. (search summary only) — [Docker Hub cbinckly/speaches](https://hub.docker.com/r/cbinckly/speaches)
- An NVIDIA forum thread reports the Whisper medium model being killed (out of memory) on a Jetson Orin Nano 8GB. (search summary only) — [NVIDIA developer forum](https://forums.developer.nvidia.com/t/title-whisper-medium-model-getting-killed-on-jetson-orin-nano/339185)
- jetson-containers lists speech packages including whisper, whisper_trt, faster-whisper, whisperx, piper-tts and riva-client. (search summary only) — [dusty-nv/jetson-containers](https://github.com/dusty-nv/jetson-containers)

Korean accuracy:
- Zero-shot OpenAI Whisper large-v3 is reported at 17.03% CER on KsponSpeech eval_clean (3,000 samples) by a vendor model card; the same card reports 8.68% for its own fine-tuned model. Self-reported; the search summary did not make clear which of the vendor's two cards carries the table. (search summary only) — [batiai/batisay-ko-turbo model card](https://huggingface.co/batiai/batisay-ko-turbo)
- A Whisper large-v3-turbo fine-tune on Zeroth-Korean reports 2.06% test CER. In-domain training, so not comparable with zero-shot results. (search summary only) — [Whisper-Large-v3-turbo-STT-Zeroth-KO-v2](https://huggingface.co/o0dimplz0o/Whisper-Large-v3-turbo-STT-Zeroth-KO-v2)
- Sherpa-ONNX compatible Korean streaming Zipformer (`kangkyu/icefall-asr-ko-streaming-zipformer-174m`, about 155.7 M parameters, trained on KsponSpeech plus AIHub data): KsponSpeech eval CER with sherpa-onnx int8 of 8.255% at chunk-16, 7.815% at chunk-32, 7.53% at chunk-64; offline best 7.16% with PyTorch and KenLM rescoring. Author-reported. A smaller 72 M sibling trained on KsponSpeech 1,000 h also exists. (search summary only) — [kangkyu/icefall-asr-ko-streaming-zipformer-174m](https://huggingface.co/kangkyu/icefall-asr-ko-streaming-zipformer-174m)
- Official k2-fsa Korean models: `sherpa-onnx-streaming-zipformer-korean-2024-06-16` (converted from a KsponSpeech pruned-transducer-stateless7-streaming model, Zipformer v1) and `sherpa-onnx-zipformer-korean-2024-06-24` (non-streaming). The model card gives no CER, no licence and no file sizes. — [k2-fsa streaming Korean Zipformer](https://huggingface.co/k2-fsa/sherpa-onnx-streaming-zipformer-korean-2024-06-16); [k2-fsa offline Korean Zipformer](https://huggingface.co/k2-fsa/sherpa-onnx-zipformer-korean-2024-06-24)
- KsponSpeech contains 969 hours of open-domain dialogue from about 2,000 native Korean speakers. (search summary only) — [kangkyu model card](https://huggingface.co/kangkyu/icefall-asr-ko-streaming-zipformer-174m)
- SenseVoice-Small: a third-party blog reports 8.28% CER on Korean versus 5.59% for Whisper large-v3, attributing the numbers to the FunAudioLLM paper's Common Voice benchmark, and quotes 70 ms per 10 s of audio (a GPU figure, not Jetson). Not verified against the paper. (search summary only) — [Whisper Notes blog](https://whispernotes.app/en/blog/sensevoice-fastest-cjk-transcription)
- SenseVoice licence conflict: one ONNX conversion says the weights are under the FunASR Model Open Source License Agreement v1.1 and are not Apache-2.0 or OSI-approved, with only the code MIT; another ONNX repository lists Apache-2.0. (search summary only) — [handy-computer/SenseVoiceSmall-gguf](https://huggingface.co/handy-computer/SenseVoiceSmall-gguf); contradicted by [DennisHuang648/SenseVoiceSmall-onnx](https://huggingface.co/DennisHuang648/SenseVoiceSmall-onnx)
- A 2026 Korean telemedicine paper argues CER is more appropriate than WER for evaluating Korean ASR. (search summary only) — [Gyeongsang National University repository](https://scholarworks.gnu.ac.kr/item/e79f88fa-3eea-48cf-81dc-c918ff865d30)

NVIDIA Riva:
- Riva support matrix: release 2.19.0 targets Jetson Orin with JetPack 6.0; releases 2.24.0 and 2.26.0 target Jetson Thor with JetPack 7.x only. — [Riva support matrix](https://docs.nvidia.com/deeplearning/riva/user-guide/docs/support-matrix/support-matrix.html)
- Riva 2.26.0 embedded unified-memory figures: parakeet-1-1b-ctc streaming 4.3 GB (plus 6.8 GB with the diarizer), parakeet-1-1b-rnnt multilingual streaming 12 GB, nemotron-asr en-US with diarizer 4 GB, magpie TTS streaming 8.5 GB. — [Riva support matrix](https://docs.nvidia.com/deeplearning/riva/user-guide/docs/support-matrix/support-matrix.html)
- On embedded in 2.19.0, supported models are conformer-ctc, parakeet-0.6b-ctc, parakeet-1.1b-ctc, megatron NMT and fastpitch-hifigan TTS; whisper-large-v3, canary and magpie are not supported on embedded in that release. The matrix page does not list ko-KR. — [Riva support matrix](https://docs.nvidia.com/deeplearning/riva/user-guide/docs/support-matrix/support-matrix.html)
- NGC lists a Korean (ko-KR) Citrinet-1024 ASR model and a Korean n-gram language model. (search summary only) — [NGC speechtotext_ko_kr_citrinet](https://catalog.ngc.nvidia.com/orgs/nvidia/tao/models/speechtotext_ko_kr_citrinet/-)
- An NVIDIA blog (June 2023, Riva on Orin Nano dev kit) says that on the 8 GB board the streaming and offline ASR models cannot be loaded at the same time because of DRAM limits, and offline models need a RAM optimisation procedure first. (search summary only) — [NVIDIA developer blog (Japanese)](https://developer.nvidia.com/ja-jp/blog/nvidia-riva-install-japanese-asr-to-jetson-orin-nano-devkit)
- A forum reply says current Riva quickstart targets Jetson Thor and points Orin users on newer JetPack to "nemo-speech.cpp". Forum reply, not a release note. (search summary only) — [NVIDIA developer forum](https://forums.developer.nvidia.com/t/nvidia-riva-support-for-jetson-orin-nano-with-jetpack-7-2/378939)

Vosk:
- A commercial STT site lists Vosk at 12.0% WER for Korean without naming the model version, test set or method. Treat as unverified. (search summary only) — [stt.ai Korean page](https://stt.ai/transcribe/korean/)

### Inferences
- RTF computed from the `whisper_trt` table (time divided by 20 s): tiny.en 0.087 (openai-whisper), 0.043 (faster-whisper), 0.032 (whisper_trt); base.en 0.128 (openai-whisper), 0.043 (whisper_trt). From the Speaches figure, faster-whisper small is about RTF 0.15. These are short-utterance, GPU-idle figures; they will be worse while navigation and perception share the GPU.
- Memory budget: Whisper tiny/base cost roughly 0.4 to 0.7 GB of the shared 8 GB. Whisper small is plausible; medium is at or past the limit by the forum report; large-v3 and large-v3-turbo should be assumed not to fit alongside navigation without measurement. Riva is a poor fit: its current releases do not target Orin on JetPack 6.2, and even its single-model footprints (4 GB and up) would take half the board.
- The published Orin Nano Whisper numbers are for English-only `.en` models. Korean requires the multilingual checkpoints, and small multilingual Whisper models are markedly weaker on Korean than large ones (zero-shot large-v3 already sits near 17% CER on conversational KsponSpeech), so Whisper tiny/base are unlikely to be adequate for Korean commands without fine-tuning.
- A CPU-only sherpa-onnx streaming Zipformer for Korean (about 8% CER on KsponSpeech, author-reported) avoids competing for the GPU and gives partial results while the user is speaking, which suits short robot commands. A fixed command vocabulary also allows fuzzy matching on the transcript, which tolerates a CER of this size.
- KsponSpeech is spontaneous conversation; short, clearly spoken commands should score better than these corpus figures, but robot servo noise and distance will push the other way. Only an on-robot test set settles this.

### Gaps
- whisper.cpp on Orin Nano: no measured RTF or memory figure was retrieved.
- No measured RTF or memory for any sherpa-onnx Korean model on Jetson was found, nor for SenseVoice on Jetson.
- No head-to-head Korean comparison of Whisper large-v3-turbo, SenseVoice and Zipformer on the same test set with the same text normalisation was found.
- Vosk Korean model: the official model list excerpt retrieved did not show a Korean entry; existence, size and WER of a Vosk Korean model are unconfirmed.
- WhisperTRT with multilingual checkpoints (needed for Korean) is undocumented on its README.
- Unverified recollection: faster-whisper on Jetson needs CTranslate2 built from source with CUDA (no aarch64 CUDA wheel), which is why container images such as jetson-containers are normally used. Not confirmed in this session.
- Whether Riva 2.19.0 for JetPack 6.0 runs on JetPack 6.2 (L4T R36.4), and whether a Korean model is deployable on embedded in that release, was not confirmed.

## 4. Cloud ASR alternatives for a hybrid design

### Takeaway
Korean-specialised cloud services report roughly 4 to 6% CER, well ahead of anything that fits on the Orin Nano, but all figures found are vendor-published and no Korean latency comparison was found.

### Cited Findings
- A Soniox marketing page lists Korean CER and list prices: Soniox async 4.3% at about 0.10 USD per hour, RTZR (Return Zero) STT 4.66% at about 0.69 USD per hour, NAVER CLOVA Speech 9.09% at about 0.83 USD per hour. The CLOVA figure is taken from RTZR's own comparison page. Vendor numbers. (search summary only) — [Soniox Korea page](https://soniox.com/korea)
- Return Zero is reported at 5.91 to 6.18% CER on KsponSpeech eval_clean in a third-party vendor's model card. (search summary only) — [batiai/batisay-ko-turbo model card](https://huggingface.co/batiai/batisay-ko-turbo)
- OpenAI gpt-4o-transcribe is priced at 0.36 USD per hour according to a Soniox comparison page. (search summary only) — [Soniox vs OpenAI, Korean](https://soniox.com/compare-stt/soniox-vs-openai/korean)
- A 2026 clinical study using gpt-4o-transcribe on Korean nursing notes reports a baseline CER of 0.2336 (23.4%). Narrow medical domain, not a general benchmark. (search summary only) — [JMIR 2026](https://www.jmir.org/2026/1/e91696/PDF)
- A third-party guide says there is no published Korean WER for Google Chirp. (search summary only) — [Korean transcription guide](https://convertaudiototext.com/blog/korean-transcription-guide)

### Inferences
- A hybrid design is reasonable: on-device streaming ASR handles a closed set of motion and safety commands with no network dependence, and a cloud service is used only for open-ended utterances that are passed to an LLM, when a network is present.
- Safety-relevant commands such as "stop" must never depend on the cloud path, because its latency and availability are not under the robot's control.

### Gaps
- No measured end-to-end latency for Korean on any cloud ASR was found.
- No independent (non-vendor) Korean cloud ASR benchmark was found.
- Current pricing and Korean accuracy for NAVER CLOVA Speech, Google Cloud Speech-to-Text (Chirp), Azure Speech and Deepgram were not retrieved from primary sources.
- Data-residency and privacy terms of each service were not researched.

## 5. Voice activity detection, servo noise, echo and barge-in

### Takeaway
Silero VAD is the standard choice: MIT-licensed, about 2 MB, under 1 ms per 30 ms chunk on one CPU thread. Nothing was found on speech recognition under hexapod servo noise or on echo cancellation for this microphone array, so both must be tested on the robot.

### Cited Findings
- Silero VAD is published under the MIT licence; the JIT model is about two megabytes; one audio chunk (30+ ms) takes less than 1 ms on a single CPU thread; it supports 8000 Hz and 16000 Hz; it was trained on corpora covering over 6,000 languages; ONNX runtime is supported and "may even run up to 4-5x faster" in some conditions. — [snakers4/silero-vad](https://github.com/snakers4/silero-vad)
- The same page's licence badge alt text reads "CC BY-NC 4.0", which conflicts with the stated MIT licence; the LICENSE file should be checked directly. — [snakers4/silero-vad](https://github.com/snakers4/silero-vad)
- `whisper_ros` integrates Silero VAD ahead of whisper.cpp and can run the VAD on CUDA (`-DONNX_GPU=ON`, launch argument `silero_vad_use_cuda:=True`). — [mgonzs13/whisper_ros](https://github.com/mgonzs13/whisper_ros)
- The Hiwonder chapter names noise reduction as part of the array's processing chain but gives no detail. — [Hiwonder ROSpider wiki, ch. 9](https://wiki.hiwonder.com/projects/ROSpider/en/jetson-nano-version/docs/9_Voice_Control_Course.html)
- Hiwonder's manual describes the WonderEcho Pro voice box as having a built-in noise-cancelling microphone and a speaker. (search summary only) — [ROSpider user manual](https://wiki.hiwonder.com/projects/ROSpider/en/jetson-nano-version/docs/1_ROSpider_User_Manual.html)

### Inferences
- Silero VAD on CPU costs effectively nothing, so there is no reason to put it on the GPU on this board.
- A hexapod has 18 servos running whenever it walks. The simplest robust policy is to gate listening on robot state: accept a full command only when the gait is stopped or slow, and keep only a short stop word active during motion. This needs a recorded test set of commands at each gait speed.
- Barge-in during TTS playback needs either acoustic echo cancellation or simply muting recognition while the robot is speaking (half-duplex). Half-duplex is the low-risk default; whether the array's firmware does echo cancellation is unknown.

### Gaps
- No published measurements of ASR accuracy under servo or motor noise for this class of robot were found.
- Whether the iFLYTEK array has a playback reference input for acoustic echo cancellation was not found.
- Software echo-cancellation options on Linux (for example PipeWire or PulseAudio WebRTC echo-cancel modules, SpeexDSP) were not researched in this session.
- Silero VAD's current version number and its behaviour on Korean speech specifically were not retrieved.

## 6. Text-to-speech with Korean on Jetson

### Takeaway
Korean on-device TTS options with permissive terms exist: MeloTTS-Korean (MIT, claimed real-time on CPU) and Supertonic (ONNX, Korean supported, about 99 M parameters). Piper has no confirmed official Korean voice (only a third-party model was found), and Riva TTS is too heavy for this board.

### Cited Findings
- MeloTTS-Korean (myshell-ai): MIT licence, "free for both commercial and non-commercial use"; described as "fast enough for CPU real-time inference" with no benchmark given; used as `TTS(language='KR', device='cpu' or 'cuda:0')`. — [myshell-ai/MeloTTS-Korean](https://huggingface.co/myshell-ai/MeloTTS-Korean)
- sherpa-onnx has a conversion script for MeloTTS and says more MeloTTS models can be converted by the user. (search summary only) — [sherpa-onnx VITS models](https://csukuangfj.github.io/sherpa/onnx/tts/pretrained_models/vits.html)
- Supertonic (Supertone): Supertonic 2 covered English, Korean, Spanish, Portuguese and French; Supertonic 3 is about 99 M parameters across its ONNX assets, covers 31 languages, and the PyPI package has a Korean command-line example with `--lang ko`; 10 preset voice styles (M1 to M5, F1 to F5) are reported to work with Korean. Speed claims come from third-party articles. (search summary only) — [supertonic on PyPI](https://pypi.org/project/supertonic/1.2.1/); [Supertonic 3 article](https://mer.vin/2026/06/supertonic-3-99m-on-device-tts-with-onnx-31-languages-and-1200-chars-sec/)
- Kokoro is Apache-2.0 and is listed as supporting Korean among other languages, but one site notes that non-English Kokoro depends on a phonemisation step that is not fully local in its setup. The Kokoro model documented in sherpa-onnx is described as Chinese plus English, 53 speakers. (search summary only) — [Picovoice on-device TTS overview](https://picovoice.ai/blog/on-device-tts/); [sherpa-onnx Kokoro docs](https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/kokoro.html)
- Piper: an ONNX VITS-based engine; a third-party Korean Piper model trained on KSS exists (`neurlang/piper-onnx-kss-korean`), built for the piper-rs project. No official Korean voice appeared in the results. A Picovoice article says Piper is GPLv3 and reports 2.6 GB peak memory and 1,720 ms first-audio latency; Picovoice sells a competitor, so treat the numbers with caution. (search summary only) — [neurlang/piper-onnx-kss-korean](https://huggingface.co/neurlang/piper-onnx-kss-korean); [Picovoice on-device TTS overview](https://picovoice.ai/blog/on-device-tts/)
- Riva TTS: magpie TTS streaming needs 8.5 GB unified memory on embedded in Riva 2.26.0 (Jetson Thor); fastpitch-hifigan is the embedded TTS in 2.19.0. The matrix lists no TTS languages. — [Riva support matrix](https://docs.nvidia.com/deeplearning/riva/user-guide/docs/support-matrix/support-matrix.html)
- jetson-containers includes piper-tts and a Wyoming Piper wrapper (tag seen: `dustynv/wyoming-piper:master-r36.2.0`). (search summary only) — [dusty-nv/jetson-containers](https://github.com/dusty-nv/jetson-containers)
- The Hiwonder voice node gives spoken feedback through `voice_play.play(...)`; the engine behind it is not stated. — [Hiwonder ROSpider wiki, ch. 9](https://wiki.hiwonder.com/projects/ROSpider/en/jetson-nano-version/docs/9_Voice_Control_Course.html)

### Inferences
- For a robot that answers with a small set of fixed phrases, the cheapest solution is to synthesise the phrases once (with any engine, on a workstation) and play WAV files, which costs no memory at run time. Live TTS is needed only for LLM-generated replies.
- For live Korean TTS, MeloTTS-Korean and Supertonic are the two candidates to trial on CPU; both avoid the GPU. Riva TTS is ruled out by memory.

### Gaps
- No measured latency, RTF or memory for any Korean TTS on Jetson Orin Nano was found.
- No independent Korean TTS quality comparison (MOS or similar) was found.
- The licence of Supertonic's model weights was not retrieved; check before use.
- Whether a pre-converted Korean MeloTTS model ships in sherpa-onnx's model list was not confirmed.
- The licence of the KSS dataset behind the third-party Korean Piper voice was not checked; unverified recollection is that KSS is non-commercial.
- Coqui TTS / XTTS: nothing retrieved. Unverified recollection: XTTS-v2 supports Korean, its weights are under the non-commercial Coqui Public Model License, and it needs several GB of GPU memory, which makes it a poor fit for this board.
- Cloud TTS (Google, Azure, NAVER CLOVA Voice, OpenAI) Korean quality, pricing and latency were not researched.

## 7. ROS 2 packages that wrap these engines

### Takeaway
`whisper_ros` (MIT, Humble supported, Silero VAD plus whisper.cpp with a CUDA build flag) is the most complete ready-made ROS 2 speech-to-text package found; jetson-containers supplies Jetson builds of faster-whisper, whisper_trt, Piper and a Riva client. No ROS 2 wrapper for sherpa-onnx was found in this session.

### Cited Findings
- `mgonzs13/whisper_ros`: MIT licence; supports Humble, Iron, Jazzy, Kilted, Lyrical and Rolling from the `main` branch; depends on `mgonzs13/audio_common`, Silero VAD and whisper.cpp; CUDA enabled with `-DGGML_CUDA=ON` (Whisper) and `-DONNX_GPU=ON` (Silero); launch `whisper_bringup whisper.launch.py`; action `/whisper/listen` of type `whisper_msgs/action/STT`; default language `"en"`; no default model (repo, filename and path are empty); the README has no Jetson notes. — [mgonzs13/whisper_ros](https://github.com/mgonzs13/whisper_ros)
- `ros-ai/ros2_whisper`: a whisper.cpp inference action server for ROS 2, now under the ros-ai organisation. Licence and Humble status not confirmed. (search summary only) — [ros-ai/ros2_whisper](https://github.com/ros-ai/ros2_whisper)
- `dusty-nv/jetson-containers` speech category: whisper, whisper_trt, faster-whisper, whisperx, piper-tts, riva-client, espeak and others; a `dustynv/faster-whisper:r36.4.0` tag is reported by a third-party guide as running an OpenAI-compatible STT server on port 8000. (search summary only) — [dusty-nv/jetson-containers](https://github.com/dusty-nv/jetson-containers)
- Wyoming-protocol wrappers for Whisper and Piper exist in jetson-containers (`packages/smart-home/wyoming`). (search summary only) — [jetson-containers wyoming-whisper](https://github.com/dusty-nv/jetson-containers/blob/master/packages/smart-home/wyoming/wyoming-whisper)
- NVIDIA's Riva client does not need a local GPU and has minimal hardware requirements. (search summary only) — [Riva support matrix](https://docs.nvidia.com/deeplearning/riva/user-guide/docs/support-matrix/support-matrix.html)
- Hiwonder's own package `xf_mic_asr_offline` exposes `/asr_node/voice_words` (std_msgs String) and `/awake_node/angle` (Int32), which is a simple interface that any replacement recogniser can mimic. — [Hiwonder ROSpider wiki, ch. 9](https://wiki.hiwonder.com/projects/ROSpider/en/jetson-nano-version/docs/9_Voice_Control_Course.html)

### Inferences
- Two integration shapes are available: (a) a native ROS 2 node such as `whisper_ros` built with CUDA inside the robot workspace, or (b) an engine in its own container exposing an HTTP or Wyoming endpoint, with a thin ROS 2 node that captures audio and publishes text. Shape (b) isolates the heavy Python and CUDA dependencies from the ROS 2 Humble workspace and makes it easy to swap the engine or point the same node at a cloud service.
- For sherpa-onnx (Korean Zipformer, KWS, TTS), a thin custom node around its Python or C++ API is likely required. Publishing on the same topic names and types as Hiwonder's node (`String` text plus `Int32` angle) keeps downstream code unchanged.

### Gaps
- Licence of `mgonzs13/audio_common` was not confirmed.
- No maintained ROS 2 Humble wrapper for sherpa-onnx, Piper or MeloTTS was identified in this session; they may exist.
- Whether `whisper_ros` builds cleanly with CUDA on JetPack 6.2 was not found.
- The licence of `dusty-nv/jetson-containers` and of `NVIDIA-AI-IOT/whisper_trt` was not read from the repositories (unverified recollection: both MIT).
- Jetson AI Lab tutorial pages were not fetched; no benchmark figures from jetson-ai-lab.com are included.

## 8. What the Hiwonder ROSpider official stack does for voice

### Takeaway
The documented ROSpider voice course is fully offline command-word recognition through the iFLYTEK array and SDK (wake word, then one of about eight fixed commands, plus turning toward the speaker using the wake angle). Hiwonder's product pages also advertise large-model voice interaction through the separate WonderEcho Pro voice box with "online and local deployment", but the specific cloud services were not identified in the pages retrieved.

### Cited Findings
- The voice control experiment launches `voice_control_move.launch.py`, waits for the wake word "Hello Hiwonder", then acts on commands go forward, go backward, turn left, turn right, move left, move right, dance and come here, using `/asr_node/voice_words` and `/awake_node/angle`. — [Hiwonder ROSpider wiki, ch. 9](https://wiki.hiwonder.com/projects/ROSpider/en/jetson-nano-version/docs/9_Voice_Control_Course.html)
- The chapter describes offline recognition only; no online or cloud ASR is described at run time. The only cloud interaction is registering on iFLYTEK's platform to obtain the APPID and resource file. — [Hiwonder ROSpider wiki, ch. 9](https://wiki.hiwonder.com/projects/ROSpider/en/jetson-nano-version/docs/9_Voice_Control_Course.html)
- Two voice devices are covered: the 6-mic array (plugged into the USB hub) and the WonderEcho Pro AI voice box; the WonderEcho Pro's language is changed by flashing firmware, the array's with a desktop tool. — [Hiwonder ROSpider wiki, ch. 9](https://wiki.hiwonder.com/projects/ROSpider/en/jetson-nano-version/docs/9_Voice_Control_Course.html)
- The ROSpider product page says the robot integrates large language, voice and vision models with support for both online and local deployment; a reseller listing says it interprets voice commands "via a large speech model" and its title mentions ChatGPT. Neither names the ASR provider. (search summary only) — [Hiwonder ROSpider product page](https://hiwonder.com/products/rospider); [RobotShop listing](https://robotshop.com/products/hiwonder-rospider-ros2-hexapod-robot-with-jetson-raspberry-pi-multimodal-large-ai-models-chatgpt-3d-vision-slam-mapping-navigation-standard-kit-with-raspberry-pi-5-8gb)
- The same offline voice chapter exists across Hiwonder's other robots (JetRover, JetAcker, JetArm, ROSOrin, LanderPi), indicating a shared `xf_mic_asr_offline` package. (search summary only) — [Hiwonder ROSOrin wiki, voice chapter](https://wiki.hiwonder.com/projects/ROSOrin/en/jetson-orin-nano-version/docs/8_Voice_Control_Course.html)

### Inferences
- The vendor stack has two separate voice paths: (1) iFLYTEK offline command words via the ring array, Chinese or English only; (2) a large-model chapter that most likely uses the WonderEcho Pro for wake word and audio and calls cloud ASR, LLM and TTS APIs. Neither path provides Korean out of the box.
- The vendor node structure (text topic plus angle topic, then a small Python node mapping phrases to motions) is a usable reference design; the recogniser behind `/asr_node/voice_words` is the part to replace for Korean.

### Gaps
- The ROSpider large-AI-model chapter of the wiki was not located or read, so the exact cloud services it calls (for example which ASR, LLM and TTS vendors, and whether an "offline ASR mode" exists there) are not confirmed. This should be read directly from the wiki's large-model chapter and from the vendor source tree on the robot.
- The wiki copy retrieved is labelled `jetson-nano-version`; an Orin Nano specific copy was not found.
- Which voice device (ring array, WonderEcho Pro, or both) is fitted to this particular robot was not determined; the task statement says the 6-mic ring array.
