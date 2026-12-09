from __future__ import annotations

import streamlit as st

from app.components.header import HeaderComponent
from app.services.registration_service import SpeakerRegistrationService
from app.services.speaker_embedding_service import SpeakerEmbeddingService


class OriginalVoiceRegistrationPage:
    MIC_SAMPLES_KEY = "voxguard_registration_mic_samples"
    MIC_COUNTER_KEY = "voxguard_registration_mic_counter"
    UPLOAD_COUNTER_KEY = "voxguard_registration_upload_counter"

    def __init__(self, registration: SpeakerRegistrationService, header: HeaderComponent) -> None:
        self.registration, self.header = registration, header

    def render(self) -> None:
        self.header.render("SPEAKER ENROLLMENT", "Original Voice Registration", "Create a profile from multiple consented speech samples. Raw audio is processed temporarily and not stored.")
        notice = st.session_state.pop("voxguard_registration_notice", None)
        if notice:
            st.success(notice)
        store = self.registration.store
        if not store.encryption_ready():
            st.warning("Embedding encryption is not configured. Profile listing and deletion still work, but registration requires an encryption key and the cryptography package.")
            st.code("python -c \"from app.services.biometric_store import BiometricStore; print(BiometricStore.generate_key())\"\n$env:VOXGUARD_EMBEDDING_KEY = '<generated-key>'\npython -m streamlit run streamlit_app.py", language="powershell")
            st.caption("Store the key in a secrets manager or protected environment setting. Do not commit it or place it in the SQLite database.")

        st.subheader("Register a speaker")
        upload_version = st.session_state.setdefault(self.UPLOAD_COUNTER_KEY, 0)
        display_name = st.text_input("Profile display name", max_chars=100, key=f"registration_display_name_{upload_version}")
        consent = st.checkbox("I have the speaker’s consent to process and store encrypted voice embeddings.", key=f"registration_consent_{upload_version}")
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
            recording = recorder("Record a voice sample", sample_rate=16000, key=f"registration_mic_{mic_counter}")
            if recording is not None and st.button("Add microphone sample", key=f"registration_add_mic_{mic_counter}"):
                staged.append((f"microphone_sample_{len(staged) + 1}.wav", recording.getvalue()))
                st.session_state[self.MIC_COUNTER_KEY] = mic_counter + 1
                st.rerun()
        else:
            st.info("Microphone recording is unavailable in this Streamlit version; upload at least two WAV, FLAC, or OGG samples.")

        samples = [(item.name, item.getvalue()) for item in (uploaded or [])]
        samples.extend(staged)
        st.caption(f"Ready to enroll: {len(samples)} sample(s). At least two valid samples are required.")
        with st.expander("Temporary microphone samples"):
            if staged:
                for index, (name, payload) in enumerate(staged, start=1):
                    left, right = st.columns([3, 1])
                    left.write(f"{index}. {name} · {len(payload) / 1024:.1f} KB")
                    if right.button("Remove", key=f"remove_registration_sample_{index}"):
                        staged.pop(index - 1)
                        st.rerun()
            else:
                st.caption("No microphone samples staged.")

        if st.button("Create encrypted speaker profile", type="primary", disabled=not consent or not display_name.strip() or len(samples) < 2 or not store.encryption_ready()):
            try:
                with st.spinner("Validating samples and extracting ECAPA-TDNN embeddings…"):
                    profile = self.registration.register(display_name, samples)
                st.session_state[self.MIC_SAMPLES_KEY] = []
                st.session_state[self.MIC_COUNTER_KEY] = st.session_state.get(self.MIC_COUNTER_KEY, 0) + 1
                st.session_state[self.UPLOAD_COUNTER_KEY] = upload_version + 1
                st.session_state["voxguard_registration_notice"] = f"Profile created: {profile['profile_id']} ({profile['sample_count']} samples). Raw recordings were not saved."
                st.rerun()
            except (ValueError, RuntimeError, OSError) as exc:
                st.error(f"Registration could not be completed: {exc}")
            except Exception as exc:
                st.error(f"Speaker model error: {exc}")

        st.divider()
        st.subheader("Registered profiles")
        profiles = self.registration.list_profiles()
        if not profiles:
            st.info("No speaker profiles are registered yet.")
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
