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
            st.error(
                "Registration is currently disabled because embedding encryption is not ready. "
                "Install the speaker requirements, set VOXGUARD_EMBEDDING_KEY, then restart Streamlit."
            )
            st.code(
                "python -c \"from app.services.biometric_store import BiometricStore; print(BiometricStore.generate_key())\"\n"
                "$env:VOXGUARD_EMBEDDING_KEY = '<generated-key>'\n"
                "python -m streamlit run streamlit_app.py",
                language="powershell",
            )
            st.caption("The key must stay outside the project and database. A running Streamlit process must be restarted after configuring it.")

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
            recording = recorder("Record a voice sample", sample_rate=16000, key=f"registration_mic_{mic_counter}")
            if recording is not None:
                st.caption("Microphone recording captured. Add it below to include it in this profile.")
                if st.button("Add microphone sample", key=f"registration_add_mic_{mic_counter}"):
                    staged.append((f"microphone_sample_{len(staged) + 1}.wav", recording.getvalue()))
                    st.session_state[self.MIC_COUNTER_KEY] = mic_counter + 1
                    st.rerun()
        else:
            st.info("Microphone recording is unavailable in this Streamlit version; upload at least two WAV, FLAC, or OGG samples.")

        samples = [(item.name, item.getvalue()) for item in (uploaded or [])]
        samples.extend(staged)
        st.caption(f"Samples ready: {len(samples)} · Required: at least {self.registration.MIN_SAMPLES} valid recordings.")
        with st.expander("Samples queued for registration", expanded=bool(samples)):
            if samples:
                for index, (name, payload) in enumerate(samples, start=1):
                    st.write(f"{index}. {name} · {len(payload) / 1024:.1f} KB")
            else:
                st.caption("No samples queued. After recording each microphone sample, press Add microphone sample.")

        can_register = bool(display_name.strip()) and consent and len(samples) >= self.registration.MIN_SAMPLES and store.encryption_ready()
        if not store.encryption_ready():
            st.info("Next step: restart this page with the configured encryption key. The registration button is disabled until then.")
        elif not display_name.strip():
            st.info("Enter a profile display name to continue.")
        elif not consent:
            st.info("Confirm consent before creating a biometric profile.")
        elif len(samples) < self.registration.MIN_SAMPLES:
            st.info(f"Add {self.registration.MIN_SAMPLES - len(samples)} more recording(s) before registration.")
        else:
            st.success("Ready to register. Each sample will be validated before a profile is saved.")

        if st.button("Create encrypted speaker profile", type="primary", disabled=not can_register):
            try:
                with st.spinner("Validating samples and extracting ECAPA-TDNN embeddings…"):
                    profile = self.registration.register(display_name, samples)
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
