from unittest.mock import Mock, patch

import pytest
from google.auth.credentials import Credentials  # type: ignore
from google.cloud import discoveryengine_v1alpha  # type: ignore
from langchain_core.documents import Document
from pytest import approx

from langchain_google_community.vertex_rank import VertexAIRank


# Fixtures for common setup
@pytest.fixture
def mock_rank_service_client() -> Mock:
    mock_client = Mock(spec=discoveryengine_v1alpha.RankServiceClient)
    mock_client.rank.return_value = discoveryengine_v1alpha.RankResponse(
        records=[
            discoveryengine_v1alpha.RankingRecord(
                id="1", content="Document 1", title="Title 1", score=0.9
            ),
            discoveryengine_v1alpha.RankingRecord(
                id="2", content="Document 2", title="Title 2", score=0.8
            ),
        ]
    )
    return mock_client


@pytest.fixture
def ranker(mock_rank_service_client: Mock) -> VertexAIRank:
    return VertexAIRank(
        project_id="test-project",
        location_id="test-location",
        ranking_config="test-config",
        title_field="source",
        client=mock_rank_service_client,
    )


# Unit tests
def test_vertex_ai_ranker_initialization(mock_rank_service_client: Mock) -> None:
    ranker = VertexAIRank(
        project_id="test-project",
        location_id="test-location",
        ranking_config="test-config",
        title_field="source",
        client=mock_rank_service_client,
        timeout=5,
    )
    assert ranker.project_id == "test-project"
    assert ranker.location_id == "test-location"
    assert ranker.ranking_config == "test-config"
    assert ranker.title_field == "source"
    assert ranker.timeout == 5


@patch("google.cloud.discoveryengine_v1alpha.RankServiceClient")
def test_rerank_documents(mock_rank_service_client: Mock, ranker: VertexAIRank) -> None:
    documents = [
        Document(page_content="Document 1", metadata={"source": "Title 1"}),
        Document(page_content="Document 2", metadata={"source": "Title 2"}),
    ]
    reranked_documents = ranker._rerank_documents(
        query="test query", documents=documents
    )
    print(reranked_documents)
    assert len(reranked_documents) == 2
    assert reranked_documents[0].page_content == "Document 1"
    assert reranked_documents[0].metadata["relevance_score"] == approx(0.9)
    assert reranked_documents[0].metadata["source"] == "Title 1"
    assert reranked_documents[1].page_content == "Document 2"
    assert reranked_documents[1].metadata["relevance_score"] == approx(0.8)
    assert reranked_documents[1].metadata["source"] == "Title 2"


def test_vertex_ai_ranker_credentials_path() -> None:
    mock_creds = Mock(spec=Credentials)
    with (
        patch(
            "langchain_google_community.vertex_rank.service_account.Credentials.from_service_account_file",
            return_value=mock_creds,
        ) as mock_from_file,
        patch(
            "google.cloud.discoveryengine_v1alpha.RankServiceClient"
        ) as mock_client_cls,
    ):
        VertexAIRank(
            project_id="test-project",
            credentials_path="service-account.json",
        )

    mock_from_file.assert_called_once_with("service-account.json")
    assert mock_client_cls.call_args.kwargs["credentials"] is mock_creds


def test_vertex_ai_ranker_credentials_precedence() -> None:
    explicit_creds = Mock(spec=Credentials)
    with (
        patch(
            "langchain_google_community.vertex_rank.service_account.Credentials.from_service_account_file",
        ) as mock_from_file,
        patch(
            "google.cloud.discoveryengine_v1alpha.RankServiceClient"
        ) as mock_client_cls,
    ):
        VertexAIRank(
            project_id="test-project",
            credentials=explicit_creds,
            credentials_path="service-account.json",
        )

    mock_from_file.assert_not_called()
    assert mock_client_cls.call_args.kwargs["credentials"] is explicit_creds
