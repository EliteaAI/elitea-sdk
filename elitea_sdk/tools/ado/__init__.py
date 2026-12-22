from os import environ

# The Azure DevOps SDK computes its file cache during import. Container images
# running as non-root may have an unwritable HOME, so set a writable cache before
# importing any ADO toolkit modules.
if not environ.get("AZURE_DEVOPS_CACHE_DIR", None):
    environ["AZURE_DEVOPS_CACHE_DIR"] = "/tmp/.azure-devops"

from .test_plan import AzureDevOpsPlansToolkit
from .utils import ado_runtime_config
from .wiki import AzureDevOpsWikiToolkit
from .work_item import AzureDevOpsWorkItemsToolkit

name = "azure_devops"


def get_tools(tool_type, tool):
    config_dict = {
        # common
        "selected_tools": tool['settings'].get('selected_tools', []),
        "ado_configuration": ado_runtime_config(tool['settings']['ado_configuration'], tool['settings'].get('tokens')),
        "project": tool['settings'].get('project'),
        "limit": tool['settings'].get('limit', 5),
        "toolkit_name": tool.get('toolkit_name', ''),
        # indexer settings
        "elitea": tool['settings'].get('elitea', None),
        "llm": tool['settings'].get('llm', None),
        "pgvector_configuration": tool['settings'].get('pgvector_configuration', {}),
        "collection_name": tool['toolkit_name'],
        "doctype": 'doc',
        "embedding_model": tool['settings'].get('embedding_model'),
        "vectorstore_type": "PGVector",
        "default_wiki_identifier": tool['settings'].get('default_wiki_identifier', None),
    }
    if tool_type == 'ado_plans':
        return AzureDevOpsPlansToolkit().get_toolkit(**config_dict).get_tools()
    elif tool_type == 'ado_wiki':
        return AzureDevOpsWikiToolkit().get_toolkit(**config_dict).get_tools()
    else:
        return AzureDevOpsWorkItemsToolkit().get_toolkit(**config_dict).get_tools()
