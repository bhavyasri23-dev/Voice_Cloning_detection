"""Application composition root and page router for the VoxGuard Streamlit app."""
from __future__ import annotations

import streamlit as st

from app.components.audio_player import AudioPlayerComponent
from app.components.charts import ChartsComponent
from app.components.header import HeaderComponent
from app.components.metric_cards import MetricCardsComponent
from app.components.sidebar import SidebarComponent
from app.config import PAGE_DESCRIPTIONS
from app.pages.about import AboutPage
from app.pages.dashboard import DashboardPage
from app.pages.history import HistoryPage
from app.pages.home import HomePage
from app.pages.model_performance import ModelPerformancePage
from app.pages.original_voice_registration import OriginalVoiceRegistrationPage
from app.pages.security_analysis import SecurityAnalysisPage
from app.pages.voice_detection import VoiceDetectionPage
from app.pages.voice_identity_verification import VoiceIdentityVerificationPage
from app.services.biometric_store import BiometricStore
from app.services.combined_analysis_service import CombinedAnalysisService
from app.services.detection_service import DetectionService
from app.services.history_service import HistoryService
from app.services.metrics_service import MetricsService
from app.services.registration_service import SpeakerRegistrationService
from app.services.security_service import SecurityAnalysisService
from app.services.speaker_embedding_service import SpeakerEmbeddingService
from app.services.speaker_verification_service import SpeakerVerificationService


class VoxGuardApplication:
    """Wire services to UI controllers through constructor injection."""

    def __init__(self) -> None:
        self.header = HeaderComponent()
        self.cards = MetricCardsComponent()
        self.charts = ChartsComponent()
        self.sidebar = SidebarComponent()

        self.biometric_store = BiometricStore()
        self.detection_service = DetectionService()
        self.history_service = HistoryService(self.biometric_store)
        self.security_service = SecurityAnalysisService()
        self.combined_service = CombinedAnalysisService()
        self.metrics_service = MetricsService()
        self.embedding_service = SpeakerEmbeddingService()
        self.registration_service = SpeakerRegistrationService(self.biometric_store, self.embedding_service)
        self.verification_service = SpeakerVerificationService(self.biometric_store, self.embedding_service)

        audio_player = AudioPlayerComponent(self.detection_service)
        self.pages = {
            "Home": HomePage(self.header),
            "Dashboard": DashboardPage(self.history_service, self.header, self.cards, self.charts),
            "Original Voice Registration": OriginalVoiceRegistrationPage(self.registration_service, self.header),
            "Voice Identity Verification": VoiceIdentityVerificationPage(
                self.verification_service,
                self.detection_service,
                self.combined_service,
                self.history_service,
                self.header,
            ),
            "AI Voice Detection": VoiceDetectionPage(
                self.detection_service, self.history_service, self.header, audio_player, self.cards
            ),
            "Cybersecurity Analysis": SecurityAnalysisPage(self.security_service, self.header),
            "Detection History": HistoryPage(self.history_service, self.header),
            "Model Performance": ModelPerformancePage(self.metrics_service, self.header, self.cards, self.charts),
            "About Project": AboutPage(self.header),
        }

    def run(self) -> None:
        selected = self.sidebar.render()
        st.markdown(f'<div class="vg-page-context">{PAGE_DESCRIPTIONS[selected]}</div>', unsafe_allow_html=True)
        self.pages[selected].render()
