from hashlib import sha256

from elasticsearch import Elasticsearch

RETRIEVAL_POLICY = "prompt_sha256_v1"
PROMPT_SORT_FIELD = "prompt_sort_key"
PROMPT_SORT_MAPPING = {"type": "keyword", "doc_values": True}
PROMPT_SORT = [{PROMPT_SORT_FIELD: "asc"}]


def read_prompt_index(es: Elasticsearch, name: str, revision: str | None = None) -> tuple[str, int | None, bool]:
    indices = es.indices.get(index=name)
    if set(indices) != {name}:
        raise ValueError(f"{name!r} must identify one concrete prompt index")

    index = indices[name]
    mapping = index["mappings"]
    meta = mapping.get("_meta", {})
    field = mapping.get("properties", {}).get(PROMPT_SORT_FIELD, {})
    if (
        meta.get("retrieval_policy") != RETRIEVAL_POLICY
        or field.get("type") != "keyword"
        or not field.get("doc_values", True)
    ):
        raise ValueError(f"Index {name!r} uses a legacy schema. Build a fresh index with ds index.")

    if meta.get("dataset_revision") != revision:
        raise ValueError(f"Index {name!r} has a different dataset revision. Use a fresh index name.")

    settings = index["settings"]["index"]
    return settings["uuid"], meta.get("prompt_count"), settings.get("blocks", {}).get("write") == "true"


def build_default_index_name(
    path: str,
    subset: str | None,
    split: str,
    revision: str | None = None,
) -> str:
    """
    Build a default index name based on the dataset path, subset, and split.
    The index name is constructed as follows:
    - Start with the dataset path, replacing "/" with "_".
    - If a subset is provided, append "_{subset}" to the path.
    - Append "_{split}" to the path.
    - Append the prompt schema suffix and convert the string to lowercase.

    Args:
        path (str): The dataset path.
        subset (str | None): The dataset subset (e.g., "small", "large"), or None if not applicable.
        split (str): The dataset split (e.g., "train", "test", "validation").

    Returns:
        str: The constructed index name.
    """
    subset = f"_{subset}" if subset else ""
    suffix = f"_{sha256(revision.encode()).hexdigest()[:16]}" if revision else ""
    return f"{path}{subset}_{split}_prompt_v1{suffix}".replace("/", "_").lower()


def create_es_connection(
    host: str = "localhost",
    port: int = 9200,
    scheme: str = "http",
    connections_per_node: int = 10,
) -> Elasticsearch:
    """
    Create a connection to an Elasticsearch instance.

    Args:
        host (str): The hostname of the Elasticsearch server.
        port (int): The port number of the Elasticsearch server.
        scheme (str): The connection scheme ("http" or "https").
        connections_per_node: Maximum pooled connections to each node.

    Returns:
        Elasticsearch: An instance of the Elasticsearch client connected to the specified server.
    """
    return Elasticsearch(
        f"{scheme}://{host}:{port}",
        request_timeout=120,
        connections_per_node=connections_per_node,
    )
