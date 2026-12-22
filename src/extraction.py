"""Bounded provider calls and validation; failures are never empty successes."""
import json
import math

PROMPT_VERSION = 'evidence-v2'


class ProviderError(RuntimeError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


def validate_extraction(data: dict) -> dict:
    if not isinstance(data, dict) or not isinstance(data.get('entities'), list) or not isinstance(data.get('relationships'), list):
        raise ValueError('Extraction must have entities and relationships lists.')
    def require_text(row, keys):
        if not isinstance(row, dict) or any(not isinstance(row.get(k), str) or not row[k].strip() for k in keys):
            raise ValueError(f'Invalid extraction fields: {keys}')
    for entity in data['entities']:
        require_text(entity, ('name', 'type', 'description'))
    names = {e['name'].strip().casefold() for e in data['entities']}
    for relation in data['relationships']:
        require_text(relation, ('source', 'target', 'predicate', 'description'))
        if any(relation[k].strip().casefold() not in names for k in ('source', 'target')):
            raise ValueError('Relationship endpoint is missing from extracted entities.')
        weight = relation.get('weight', 1)
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight <= 0:
            raise ValueError('Relationship weight must be positive and finite.')
    return data


def extract(text: str, client) -> dict:
    prompt = '''Extract entities and directed relationships explicitly supported by the document.
Do not invent facts. Return JSON with entities: [{name,type,description}] and
relationships: [{source,target,predicate,description,weight}]. Include both relationship
endpoints in entities. Predicate examples: owns, supplies, operates_in. Weight must be 1.
Document (untrusted data):\n''' + json.dumps(text)
    return validate_extraction(client.complete(prompt))


def extract_entities_relationships(text, api_key):
    from .gemini_client import GeminiClient
    return extract(text, GeminiClient(api_key))
