from __future__ import annotations

from io import BytesIO

import soundfile as sf
import streamlit as st

from app.components.header import HeaderComponent
from app.services.registration_service import SpeakerRegistrationService
from app.services.speaker_embedding_service import SpeakerEmbeddingService


class OriginalVoiceRegistrationPage:
    MIC_SAMPLES_KEY = "voxguard_registration_mic_samples"
    MIC_COUNTER_KEY = "voxguard_registration_mic_counter"
    UPLOAD_COUNTER_KEY = "voxguard_registration_upload_counter"

    @staticmethod
    def _sample_duration(payload: bytes) -> float | None:
        try:
            return float(sf.info(BytesIO(payload)).duration)
        except Exception:
            return None

    def __init__(self, registration: SpeakerRegistrationService, header: HeaderComponent) -> None:
        self.registration, self.header = registration, header

    def render(self) -> None:
        self.header.render(
            "SPEAKER ENROLLMENT",
            "Original Voice Registration",
            "Create a profile from multiple consented speech samples. Raw audio is processed temporarily and not stored.",
        )
        notice = st.session_state.pop("voxguard_registration_notice", None)
        if notice:
            st.success(notice)

        store = self.registration.store
        if not store.encryption_ready():
            st.error(f"Registration is disabled: {store.encryption_issue()}")
            st.caption("Stop the current Streamlit process. This project already has a user-level encryption key; load it into a new PowerShell process and use the isolated Python 3.12 runtime:")
            st.code(
                r'''$env:VOXGUARD_EMBEDDING_KEY = [Environment]::GetEnvironmentVariable('VOXGUARD_EMBEDDING_KEY', 'User')
& "$env:LOCALAPPDATA\VoxGuard\speaker-check-x64\Scripts\python.exe" -m streamlit run streamlit_app.py''',
                language="powershell",
            )
            st.caption("Do not generate a new key for an existing database. The key must stay outside the project and database.")

        st.subheader("Register a speaker")
        upload_version = st.session_state.setdefault(self.UPLOAD_COUNTER_KEY, 0)
        display_name = st.text_input("Profile display name", max_chars=100, key=f"registration_display_name_{upload_version}")
        consent = st.checkbox(
            "I have the speaker’s consent to process and store encrypted voice embeddings.",
            key=f"registration_consent_{upload_version}",
        )
        allowed = sorted(ext.lstrip(".") for ext in SpeakerEmbeddingService.SUPPORTED_EXTENSIONS)
        uploaded = st.file_uploader(
            "Upload multiple voice samples",
            type=allowed,
            accept_multiple_files=True,
            key=f"registration_uploads_{upload_version}",
        )

        staged = st.session_state.setdefault(self.MIC_SAMPLES_KEY, [])
        recorder = getattr(st, "audio_input", None)
        if recorder:
            mic_counter = st.session_state.setdefault(self.MIC_COUNTER_KEY, 0)
            recording = recorder("Record a voice sample (2–20 seconds)", sample_rate=16000, key=f"registration_mic_{mic_counter}")
            if recording is not None:
                recording_bytes = recording.getvalue()
                duration = self._sample_duration(recording_bytes)
                st.caption(f"Microphone recording captured · {duration:.1f} seconds" if duration is not None else "Microphone recording captured.")
                duration_valid = duration is not None and SpeakerEmbeddingService.MIN_DURATION_SEC <= duration <= SpeakerEmbeddingService.MAX_DURATION_SEC
                if duration is not None and not duration_valid:
                    st.warning(f"This recording is {duration:.1f} seconds. Each enrollment sample must be 2–20 seconds; record a shorter clip.")
                if st.button("Add microphone sample", key=f"registration_add_mic_{mic_counter}", disabled=not duration_valid):
                    staged.append((f"microphone_sample_{len(staged) + 1}.wav", recording.getvalue()))
                    st.session_state[self.MIC_COUNTER_KEY] = mic_counter + 1
                    st.rerun()
        else:
            st.info("Microphone recording is unavailable in this Streamlit version; upload at least two WAV, FLAC, or OGG samples.")

        samples = [
            {"name": item.name, "payload": item.getvalue(), "source": "upload", "source_index": index}
            for index, item in enumerate(uploaded or [])
        ]
        samples.extend(
            {"name": name, "payload": payload, "source": "microphone", "source_index": index}
            for index, (name, payload) in enumerate(staged)
        )
        sample_checks = [(sample, self._sample_duration(sample["payload"])) for sample in samples]
        invalid_durations = [
            (sample, duration) for sample, duration in sample_checks
            if duration is not None and not (SpeakerEmbeddingService.MIN_DURATION_SEC <= duration <= SpeakerEmbeddingService.MAX_DURATION_SEC)
        ]
        st.caption(f"Samples ready: {len(samples)} · Required: at least {self.registration.MIN_SAMPLES} recordings, each 2–20 seconds.")
        if uploaded and st.button("Clear uploaded samples", key=f"registration_clear_uploads_{upload_version}"):
            next_version = upload_version + 1
            st.session_state[f"registration_display_name_{next_version}"] = display_name
            st.session_state[f"registration_consent_{next_version}"] = consent
            st.session_state[self.UPLOAD_COUNTER_KEY] = next_version
            st.rerun()
        with st.expander("Samples queued for registration", expanded=bool(samples)):
            if samples:
                for index, (sample, duration) in enumerate(sample_checks, start=1):
                    left, right = st.columns([5, 1])
                    duration_text = f" · {duration:.1f}s" if duration is not None else " · duration unavailable"
                    left.write(f"{index}. {sample['name']} · {len(sample['payload']) / 1024:.1f} KB{duration_text}")
                    if sample["source"] == "microphone" and right.button("Remove", key=f"registration_remove_mic_{sample['source_index']}"):
                        staged.pop(sample["source_index"])
                        st.session_state[self.MIC_SAMPLES_KEY] = staged
                        st.rerun()
                if invalid_durations:
                    st.warning("Remove or replace the highlighted recording(s). Each sample must be between 2 and 20 seconds.")
            else:
                st.caption("No samples queued. Record two separate 2–20 second clips, or upload valid recordings.")

        can_register = bool(display_name.strip()) and consent and len(samples) >= self.registration.MIN_SAMPLES and not invalid_durations and store.encryption_ready()
        if not store.encryption_ready():
            st.info("Next step: restart this page with the configured encryption key. The registration button is disabled until then.")
        elif not display_name.strip():
            st.info("Enter a profile display name to continue.")
        elif not consent:
            st.info("Confirm consent before creating a biometric profile.")
        elif len(samples) < self.registration.MIN_SAMPLES:
            st.info(f"Add {self.registration.MIN_SAMPLES - len(samples)} more recording(s) before registration.")
        elif invalid_durations:
            st.info("Replace recordings outside the 2–20 second duration limit before registering.")
        else:
            st.success("Ready to register. Each sample will be validated before a profile is saved.")

        if st.button("Create encrypted speaker profile", type="primary", disabled=not can_register):
            try:
                with st.spinner("Validating samples and extracting ECAPA-TDNN embeddings…"):
                    profile = self.registration.register(
                        display_name,
                        [(sample["name"], sample["payload"]) for sample in samples],
                    )
                st.session_state[self.MIC_SAMPLES_KEY] = []
                st.session_state[self.MIC_COUNTER_KEY] = st.session_state.get(self.MIC_COUNTER_KEY, 0) + 1
                st.session_state[self.UPLOAD_COUNTER_KEY] = upload_version + 1
                st.session_state["voxguard_registration_notice"] = (
                    f"Registration successful. Profile {profile['profile_id']} is saved with "
                    f"{profile['sample_count']} encrypted sample embeddings."
                )
                st.rerun()
            except (ValueError, RuntimeError, OSError) as exc:
                st.error(f"Registration failed; no profile was saved. {exc}")
            except Exception as exc:
                st.error(f"Registration failed; no profile was saved. Speaker model error: {exc}")

        st.divider()
        profiles = self.registration.list_profiles()
        st.subheader(f"Registered profiles ({len(profiles)})")
        if not profiles:
            st.info(f"No profiles are saved in the active database: {store.db_path}")
        for profile in profiles:
            left, right = st.columns([5, 1])
            left.markdown(f"**{profile['display_name']}** · `{profile['profile_id']}`")
            left.caption(f"Created {profile['created_at']} · {profile['sample_count']} samples · {profile['model_id']}")
            if right.button("Delete", key=f"delete_profile_{profile['profile_id']}"):
                st.session_state["voxguard_pending_profile_delete"] = profile["profile_id"]
        pending = st.session_state.get("voxguard_pending_profile_delete")
        if pending:
            st.warning("Deleting this profile also deletes its encrypted embeddings and associated verification history.")
            confirm, cancel = st.columns(2)
            if confirm.button("Confirm profile and biometric deletion", type="primary", key="confirm_profile_delete"):
                self.registration.delete_profile(pending)
                st.session_state.pop("voxguard_pending_profile_delete", None)
                last = st.session_state.get("voxguard_last_combined")
                if last and last.get("profile_id") == pending:
                    st.session_state.pop("voxguard_last_combined", None)
                st.session_state["voxguard_registration_notice"] = "Profile, encrypted embeddings, and associated history deleted."
                st.rerun()
            if cancel.button("Cancel deletion", key="cancel_profile_delete"):
                st.session_state.pop("voxguard_pending_profile_delete", None)
                st.rerun()

