# Copyright (c) 2026 EPAM Systems
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from langchain_community.document_loaders import (
    AirbyteJSONLoader)

from .EliteACSVLoader import EliteACSVLoader
from .EliteADocxMammothLoader import EliteADocxMammothLoader
from .EliteAExcelLoader import EliteAExcelLoader
from .EliteAImageLoader import EliteAImageLoader
from .EliteAJSONLoader import EliteAJSONLoader
from .EliteAJSONLinesLoader import EliteAJSONLinesLoader
from .EliteAPDFLoader import EliteAPDFLoader
from .EliteAPowerPointLoader import EliteAPowerPointLoader
from .EliteATextLoader import EliteATextLoader
from .EliteACodeLoader import EliteACodeLoader
from .EliteAMarkdownLoader import EliteAMarkdownLoader
from .EliteAPythonLoader import EliteAPythonLoader
from .EliteAEmailLoader import EliteAEmailLoader
from .EliteAHTMLLoader import EliteAHTMLLoader, EliteAXMLLoader
from enum import Enum
from elitea_sdk.runtime.langchain.constants import LOADER_MAX_TOKENS_DEFAULT


class LoaderProperties(Enum):
    LLM = 'use_llm'
    PROMPT_DEFAULT = 'use_default_prompt'
    PROMPT = 'prompt'

DEFAULT_ALLOWED_BASE = {'max_tokens': LOADER_MAX_TOKENS_DEFAULT}

DEFAULT_ALLOWED_WITH_LLM = {
    **DEFAULT_ALLOWED_BASE,
    LoaderProperties.LLM.value: False,
    LoaderProperties.PROMPT_DEFAULT.value: False,
    LoaderProperties.PROMPT.value: "",
}

# Default for image loaders - use LLM by default to properly analyze visual content
DEFAULT_ALLOWED_IMAGE_LLM = {
    **DEFAULT_ALLOWED_BASE,
    LoaderProperties.LLM.value: True,
    LoaderProperties.PROMPT_DEFAULT.value: True,
    LoaderProperties.PROMPT.value: "",
}

# max_tokens is the indexing default (EL-7900), as for Excel (EL-7251): a whole CSV
# in one chunk overflows the context window and freezes the search UI.
DEFAULT_ALLOWED_CSV = {**DEFAULT_ALLOWED_BASE, 'add_header_to_chunks': False, 'header_row_number': 1}

# skip_size_check default False here is required plumbing for the indexing-only
# force-override in content_parser.process_document_by_type (EL-TODO, temporary).
# max_tokens is the indexing default (EL-7251): an unbounded sheet overflows the
# context window; -1 stays available as an explicit override. read_file keeps
# the loader kwargs' -1, so a read still returns one chunk per sheet.
DEFAULT_ALLOWED_EXCEL = {**DEFAULT_ALLOWED_WITH_LLM, 'add_header_to_chunks': False, 'header_row_number': 1, 'sheet_name': '', 'evaluate_formulas': False, 'skip_size_check': False}

DEFAULT_ALLOWED_EMAIL = {**DEFAULT_ALLOWED_BASE, 'process_attachments': True, 'ignore_empty_body': True, 'max_attachment_depth': 2, 'max_attachment_size_mb': 10}

# Image file loaders mapping - directly supported by LLM with image_url
image_loaders_map = {
    '.png': {
        'class': EliteAImageLoader,
        'mime_type': 'image/png',
        'is_multimodal_processing': True,
        'kwargs': {},
        'allowed_to_override': DEFAULT_ALLOWED_IMAGE_LLM,
    },
    '.jpg': {
        'class': EliteAImageLoader,
        'mime_type': 'image/jpeg',
        'is_multimodal_processing': True,
        'kwargs': {},
        'allowed_to_override': DEFAULT_ALLOWED_IMAGE_LLM
    },
    '.jpeg': {
        'class': EliteAImageLoader,
        'mime_type': 'image/jpeg',
        'is_multimodal_processing': True,
        'kwargs': {},
        'allowed_to_override': DEFAULT_ALLOWED_IMAGE_LLM
    },
    '.gif': {
        'class': EliteAImageLoader,
        'mime_type': 'image/gif',
        'is_multimodal_processing': True,
        'kwargs': {},
        'allowed_to_override': DEFAULT_ALLOWED_IMAGE_LLM
    },
    '.webp': {
        'class': EliteAImageLoader,
        'mime_type': 'image/webp',
        'is_multimodal_processing': True,
        'kwargs': {},
        'allowed_to_override': DEFAULT_ALLOWED_IMAGE_LLM
    }
}

# Image file loaders mapping - require conversion before sending to LLM
image_loaders_map_converted = {
    '.bmp': {
        'class': EliteAImageLoader,
        'mime_type': 'image/bmp',
        'is_multimodal_processing': True,
        'kwargs': {},
        'allowed_to_override': DEFAULT_ALLOWED_IMAGE_LLM
    },
    '.svg': {
        'class': EliteAImageLoader,
        'mime_type': 'image/svg+xml',
        'is_multimodal_processing': True,
        'kwargs': {},
        'allowed_to_override': DEFAULT_ALLOWED_IMAGE_LLM
    }
}

# Document file loaders mapping
document_loaders_map = {
    '.txt': {
        'class': EliteATextLoader,
        'mime_type': 'text/plain',
        'is_multimodal_processing': False,
        'kwargs': {
            'autodetect_encoding': True
        },
        'allowed_to_override': DEFAULT_ALLOWED_BASE
    },
    '.yml': {
        'class': EliteATextLoader,
        'mime_type': 'application/yaml',
        'is_multimodal_processing': False,
        'kwargs': {
            'autodetect_encoding': True
        },
        'allowed_to_override': DEFAULT_ALLOWED_BASE
    },
    '.yaml': {
        'class': EliteATextLoader,
        'mime_type': 'application/yaml',
        'is_multimodal_processing': False,
        'kwargs': {
            'autodetect_encoding': True
        },
        'allowed_to_override': DEFAULT_ALLOWED_BASE
    },
    '.groovy': {
        'class': EliteATextLoader,
        'mime_type': 'text/x-groovy',
        'is_multimodal_processing': False,
        'kwargs': {
            'autodetect_encoding': True
        },
        'allowed_to_override': DEFAULT_ALLOWED_BASE
    },
    '.md': {
        'class': EliteAMarkdownLoader,
        'mime_type': 'text/markdown',
        'is_multimodal_processing': False,
        'kwargs': {},
        'allowed_to_override': DEFAULT_ALLOWED_BASE
    },
    '.mdx': {
        'class': EliteAMarkdownLoader,
        'mime_type': 'text/markdown',
        'is_multimodal_processing': False,
        'kwargs': {},
        'allowed_to_override': DEFAULT_ALLOWED_BASE
    },
    '.csv': {
        'class': EliteACSVLoader,
        'mime_type': 'text/csv',
        'is_multimodal_processing': False,
        'kwargs': {
            'encoding': 'utf-8',
            'raw_content': True,
            'cleanse': False,
            'max_tokens': -1,
            'add_header_to_chunks': False,
            'header_row_number': 1,
        },
        'allowed_to_override': DEFAULT_ALLOWED_CSV
    },
    '.xlsx': {
        'class': EliteAExcelLoader,
        'mime_type': ('application/vnd.openxmlformats-officedocument.'
                      'spreadsheetml.sheet'),
        'is_multimodal_processing': False,
        'kwargs': {
            'add_header_to_chunks': False,
            'header_row_number': 1,
            'max_tokens': -1,
            'sheet_name': '',
            'evaluate_formulas': False
        },
        'allowed_to_override': DEFAULT_ALLOWED_EXCEL
    },
    '.xls': {
        'class': EliteAExcelLoader,
        'mime_type': 'application/vnd.ms-excel',
        'is_multimodal_processing': False,
        'kwargs': {
            'excel_by_sheets': True,
            'raw_content': True,
            'cleanse': False
        },
        'allowed_to_override': DEFAULT_ALLOWED_EXCEL
    },
    '.pdf': {
        'class': EliteAPDFLoader,
        'mime_type': 'application/pdf',
        'is_multimodal_processing': False,
        'kwargs': {},
        'allowed_to_override': {**DEFAULT_ALLOWED_WITH_LLM, 'extract_images': False}
    },
    '.docx': {
        'class': EliteADocxMammothLoader,
        'mime_type': ('application/vnd.openxmlformats-officedocument.'
                      'wordprocessingml.document'),
        'is_multimodal_processing': True,
        'kwargs': {
            'extract_images': True
        },
        'allowed_to_override': {**DEFAULT_ALLOWED_WITH_LLM, 'mode': 'paged'}
    },
    # Legacy binary .doc is intentionally NOT registered: unstructured converts
    # .doc -> .docx via LibreOffice (soffice), which is not installed in the pylon
    # image, so it was never readable. Convert to .docx. (PRE-11 #5442, mirrors .ppt)
    '.json': {
        'class': EliteAJSONLoader,
        'mime_type': 'application/json',
        'is_multimodal_processing': False,
        'kwargs': {},
        'allowed_to_override': DEFAULT_ALLOWED_BASE
    },
    '.jsonl': {
        'class': EliteAJSONLinesLoader,
        'mime_type': 'application/jsonl',
        'is_multimodal_processing': False,
        'kwargs': {},
        'allowed_to_override': DEFAULT_ALLOWED_BASE
    },
    '.htm': {
        'class': EliteAHTMLLoader,
        'mime_type': 'text/html',
        'is_multimodal_processing': False,
        'kwargs': {},
        'allowed_to_override': DEFAULT_ALLOWED_WITH_LLM
    },
    '.html': {
        'class': EliteAHTMLLoader,
        'mime_type': 'text/html',
        'is_multimodal_processing': False,
        'kwargs': {},
        'allowed_to_override': DEFAULT_ALLOWED_WITH_LLM
    },
    '.xml': {
        'class': EliteAXMLLoader,
        'mime_type': 'text/xml',
        'is_multimodal_processing': False,
        'kwargs': {},
        'allowed_to_override': DEFAULT_ALLOWED_WITH_LLM
    },
    '.pptx': {
        'class': EliteAPowerPointLoader,
        'mime_type': ('application/vnd.openxmlformats-officedocument.'
                      'presentationml.presentation'),
        'is_multimodal_processing': False,
        'kwargs': {
            'mode': 'paged'
        },
        'allowed_to_override': {
            **DEFAULT_ALLOWED_WITH_LLM,
            'mode': 'paged',
            'pages_per_chunk': 5,
            'extract_images': False,
        }
    },
    # '.py': {
    #     'class': EliteAPythonLoader,
    #     'mime_type': 'text/x-python',
    #     'is_multimodal_processing': False,
    #     'kwargs': {},
    #     'allowed_to_override': DEFAULT_ALLOWED_BASE
    # }
    # Email formats (.eml and .msg) — uses unstructured for parsing
    '.eml': {
        'class': EliteAEmailLoader,
        'mime_type': 'message/rfc822',
        'is_multimodal_processing': False,
        'kwargs': {
            'process_attachments': True,
            'ignore_empty_body': True,
            'max_attachment_depth': 2,
            'max_attachment_size_mb': 10
        },
        'allowed_to_override': DEFAULT_ALLOWED_EMAIL
    },
    '.msg': {
        'class': EliteAEmailLoader,
        'mime_type': 'application/vnd.ms-outlook',
        'is_multimodal_processing': False,
        'kwargs': {
            'process_attachments': True,
            'ignore_empty_body': True,
            'max_attachment_depth': 2,
            'max_attachment_size_mb': 10
        },
        'allowed_to_override': DEFAULT_ALLOWED_EMAIL
    },
}

code_extensions = [
    '.py',  # Python
    '.js',  # JavaScript
    '.ts',  # TypeScript
    '.java',  # Java
    '.cpp',  # C++
    '.c',  # C
    '.h',  # C/C++ header
    '.hpp',  # C++ header
    '.cs',  # C#
    '.rb',  # Ruby
    '.go',  # Go
    '.php',  # PHP
    '.swift',  # Swift
    '.kt',  # Kotlin
    '.rs',  # Rust
    '.m',  # Objective-C
    '.scala',  # Scala
    '.pl',  # Perl
    '.sh',  # Shell
    '.bat',  # Batch
    '.lua',  # Lua
    '.r',  # R
    '.pas',  # Pascal
    '.asm',  # Assembly
    '.dart',  # Dart
    '.groovy',  # Groovy
    '.sql',  # SQL
    '.yml',  # YAML
    '.yaml',  # YAML
    '.jsx',  # React JSX
    '.tsx',  # React TypeScript
    '.mjs',  # ES Module JavaScript
    '.cjs',  # CommonJS JavaScript
    '.hs',  # Haskell
    '.bash',  # Bash
    '.zsh',  # Zsh
    '.pm',  # Perl module
    '.toml',  # TOML config
    '.ini',  # INI config
    '.cfg',  # Config files
    '.conf',  # Config files
    '.env',  # Environment files
]

# Text-based documentation files common in repositories
text_extensions = [
    '.txt',  # Plain text (README, LICENSE, etc.)
    '.xml',  # XML (pom.xml, web.xml, configs)
    '.csv',  # CSV data files
]

default_loader_config = {
    'class': EliteATextLoader,
    'mime_type': 'text/plain',
    'is_multimodal_processing': False,
    'kwargs': {},
    'allowed_to_override': DEFAULT_ALLOWED_BASE
}

code_loader_config = {
    'class': EliteACodeLoader,
    'mime_type': 'text/plain',
    'is_multimodal_processing': False,
    'kwargs': {},
    'allowed_to_override': DEFAULT_ALLOWED_BASE
}

code_loaders_map = {ext: code_loader_config for ext in code_extensions}
text_loaders_map = {ext: default_loader_config for ext in text_extensions}

# Combined mapping — document_loaders_map is merged last so dedicated loaders
# (e.g. EliteACSVLoader for .csv) take precedence over generic text/code fallbacks.
loaders_map = {
    **image_loaders_map,
    **image_loaders_map_converted,
    **code_loaders_map,
    **text_loaders_map,
    **document_loaders_map,
}

loaders_allowed_to_override = {
    extension: config.get('allowed_to_override')
    for extension, config in loaders_map.items()
    if 'allowed_to_override' in config
}
