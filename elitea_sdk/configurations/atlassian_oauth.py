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
                _option('read:confluence-user', 'Read users (Test connection reads the signed-in user)'),
                # Granular scopes: the Cloud REST API v2 rejects classic ones ("scope does not match")
                _option('read:page:confluence', 'Read pages (API v2)'),
                _option('write:page:confluence', 'Create and edit pages (API v2)'),
                _option('read:space:confluence', 'Read spaces (API v2)'),
                _option('read:blogpost:confluence', 'Read blog posts (API v2)'),
                _option('read:comment:confluence', 'Read comments (API v2)'),
                _option('write:comment:confluence', 'Add comments (API v2)'),
                _option('read:attachment:confluence', 'Read attachments (API v2)'),
                _option('write:attachment:confluence', 'Upload attachments (API v2)'),
                _option('read:label:confluence', 'Read labels (API v2)'),
                # REST v1 content calls (get page, attachments, update, delete) need these granular scopes
                _option('read:content-details:confluence', 'Read content details (API v1)'),
                _option('read:content.metadata:confluence', 'Read content metadata (API v1)'),
                _option('write:content:confluence', 'Create and edit content (API v1)'),
                _option('delete:page:confluence', 'Delete pages'),
            ],
            'default': ['read:confluence-content.all', 'read:confluence-space.summary', 'search:confluence',
                        'write:confluence-content', 'read:confluence-user',
                        'read:page:confluence', 'write:page:confluence', 'read:space:confluence',
                        'read:blogpost:confluence', 'read:comment:confluence', 'write:comment:confluence',
                        'read:attachment:confluence', 'write:attachment:confluence', 'read:label:confluence',
                        'read:content-details:confluence', 'read:content.metadata:confluence',
                        'write:content:confluence', 'delete:page:confluence'],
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
        # Confluence Cloud REST lives under /wiki, also on the api.atlassian.com gateway
        suffix = '/wiki' if product == 'confluence' else ''
        return f"{ATLASSIAN_API}/ex/{product}/{cloud_id}{suffix}"
    return (base_url or '').rstrip('/')
