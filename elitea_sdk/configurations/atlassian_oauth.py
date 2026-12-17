"""metadata.oauth declarations of the Atlassian credentials (#7920): providers and per-provider scopes."""
from typing import Optional

from pydantic import Field


def _option(value: str, description: str) -> dict:
    return {'value': value, 'label': value, 'description': description}


_DC_SCOPES = {
    'checkbox_options': [
        _option('READ', 'View data the user can see'),
        _option('WRITE', 'View and change data the user can change (includes READ)'),
        _option('ADMIN', 'Administer the instance as the user (includes WRITE); rarely needed'),
    ],
    'default': ['WRITE'],
}

JIRA_OAUTH = {
    'providers': ['atlassian_cloud', 'atlassian_dc'],
    'scopes': {
        'atlassian_cloud': {
            'checkbox_options': [
                _option('read:jira-work', 'Read issues, projects, boards and their content'),
                _option('write:jira-work', 'Create and edit issues, comments and worklogs'),
                _option('read:jira-user', 'Read users, groups and their profiles'),
                _option('manage:jira-project', 'Manage project settings, components and versions'),
            ],
            'default': ['read:jira-work', 'write:jira-work', 'read:jira-user'],
        },
        'atlassian_dc': _DC_SCOPES,
    },
    'login_fields': ['cloud_id', 'account'],
}

CONFLUENCE_OAUTH = {
    'providers': ['atlassian_cloud', 'atlassian_dc'],
    'scopes': {
        'atlassian_cloud': {
            'checkbox_options': [
                _option('read:confluence-content.all', 'Read pages, blog posts and comments'),
                _option('read:confluence-space.summary', 'Read space summaries'),
                _option('search:confluence', 'Search content and spaces'),
                _option('write:confluence-content', 'Create and edit pages, blog posts and comments'),
                _option('read:confluence-user', 'Read users'),
            ],
            'default': ['read:confluence-content.all', 'read:confluence-space.summary', 'search:confluence',
                        'write:confluence-content'],
        },
        'atlassian_dc': _DC_SCOPES,
    },
    'login_fields': ['cloud_id', 'account'],
}

ATLASSIAN_API = 'https://api.atlassian.com'


def cloud_id_field():
    """Filled by the platform from the sign-in (accessible-resources); never typed."""
    return Field(default=None, json_schema_extra={'hidden': True},
                 description='Atlassian Cloud site id of the signed-in login')


def oauth_api_base(product: str, base_url: str, cloud_id: Optional[str]) -> str:
    """Cloud OAuth tokens only work through api.atlassian.com; Data Center keeps its instance URL."""
    if cloud_id:
        return f"{ATLASSIAN_API}/ex/{product}/{cloud_id}"
    return (base_url or '').rstrip('/')
