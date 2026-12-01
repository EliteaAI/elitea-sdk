import logging
import re
from pathlib import Path
from typing import Dict, Optional, Any, Union
from urllib.parse import quote, urlparse

import requests
import chardet

logger = logging.getLogger(__name__)

# Use only the first 10 KB for chardet so it doesn't scan the whole file (slow for large files).
_CHARDET_SAMPLE_SIZE = 10 * 1024

# Distinguishes "no default given, raise" from a caller passing None as the default.
_UNSET = object()


def in_project(project_url: str, project_id: Optional[int]) -> str:
    """``project_url`` pointed at another project: the id is the last segment of every per-project base URL (#7719)."""
    return project_url if project_id is None else f"{project_url.rsplit('/', 1)[0]}/{int(project_id)}"


class ApiDetailsRequestError(Exception):
    ...


class PrivateSecretError(Exception):
    """ Base error for personal-project secret lookups """


class NoPersonalProject(PrivateSecretError):
    """ The executing user has no personal project to read secrets from """


class PrivateSecretNotShared(PrivateSecretError):
    """ The secret is not marked for external access, or does not exist at all.

    The platform checks the sharing flag before existence, so a missing secret is reported
    this way too; otherwise the response would reveal which secrets a user holds.
    """


class PrivateSecretNotFound(PrivateSecretError):
    """ No such secret in the executing user's personal project """


class SandboxArtifact:
    def __init__(self, client: Any, bucket_name: str):
        self.client = client
        self.bucket_name = bucket_name
        if not self.client.bucket_exists(bucket_name):
            self.client.create_bucket(bucket_name)

    def create(self, artifact_name: str, artifact_data: Any, bucket_name: str = None, check_if_exists: bool = False) -> dict:
        """Create or overwrite a file. Returns dict with filepath, file_existed (tri-state), operation_type, or error.

        Args:
            artifact_name: Target file name/key.
            artifact_data: File content (str or bytes).
            bucket_name: Bucket to write into (uses default if None).
            check_if_exists: When True, performs a HEAD request before upload to determine whether
                the file already existed. file_existed will be True or False.
                When False (default), skips the HEAD request; file_existed will be None.
        """
        try:
            if not bucket_name:
                bucket_name = self.bucket_name

            if check_if_exists:
                head_result = self.client.head_artifact_s3(bucket_name, artifact_name)
                file_existed: bool | None = head_result.get('exists', False)
            else:
                file_existed = None

            operation_type = "modify" if file_existed else "create"

            # Use S3 API for upload
            result = self.client.upload_artifact_s3(bucket_name, artifact_name, artifact_data)
            if 'error' in result:
                return {"error": result['error']}
            sanitized_name = result['sanitized_name']
            return {
                "message": f"File '{sanitized_name}' {'updated' if file_existed else 'created'} successfully",
                "filepath": result['filepath'],
                "sanitized_name": sanitized_name,
                "was_sanitized": result['was_sanitized'],
                "file_existed": file_existed,
                "operation_type": operation_type,
            }
        except Exception as e:
            logger.error(f'Error: {e}')
            return {"error": str(e)}

    def get(self,
            artifact_name: str,
            bucket_name: str = None,
            is_capture_image: bool = False,
            page_number: int = None,
            sheet_name: str = None,
            excel_by_sheets: bool = False,
            llm=None):
        """Get file content as decoded string."""
        if not bucket_name:
            bucket_name = self.bucket_name
        # Use S3 API for downloading
        data = self.client.download_artifact_s3(bucket_name, artifact_name)
        if isinstance(data, dict) and 'error' in data:
            return f"{data['error']}. {data.get('content', '')}"
        if len(data) == 0:
            # empty file might be created
            return ''
        # Use only first 10KB for chardet detection (performance optimization)
        detected = chardet.detect(data[:_CHARDET_SAMPLE_SIZE])
        if detected['encoding'] is not None:
            try:
                return data.decode(detected['encoding'])
            except Exception:
                logger.error("Error while decoding with detected encoding")
                return data.decode('utf-8', errors='replace')
        else:
            # Fallback to utf-8 with error replacement
            return data.decode('utf-8', errors='replace')

    def delete(self, artifact_name: str, bucket_name: str = None, check_exists: bool = True) -> dict:
        """Delete a file. Returns dict with message or error.

        Args:
            artifact_name: File name/key to delete.
            bucket_name: Bucket to delete from (uses default if None).
            check_exists: When True (default), performs a HEAD request before deletion.
                If the file does not exist, returns an error instead of silently succeeding.
                Set to False for idempotent S3-style deletes (no extra round-trip).
        """
        if not bucket_name:
            bucket_name = self.bucket_name
        if check_exists:
            head_result = self.client.head_artifact_s3(bucket_name, artifact_name)
            if not head_result.get('exists', True):
                return {"error": f"File '{artifact_name}' not found in bucket '{bucket_name}'"}
        # Use S3 API for delete
        result = self.client.delete_artifact_s3(bucket_name, artifact_name)
        if 'error' in result:
            return {"error": result['error']}
        return {"message": f"File '{artifact_name}' deleted successfully"}

    def list(self, bucket_name: str = None, prefix: str = '', delimiter: str = '/', return_as_string: bool = True) -> Union[str, dict]:
        """List files in bucket with folder/subfolder parsing.

        Returns dict (or str if return_as_string=True) with 'total' and 'rows'. Each row has:
        - name: display name (relative to prefix)
        - size: file size in bytes (0 for folders)
        - modified: last modified timestamp (empty for folders)
        - type: 'file' or 'folder'
        - key: full S3 key (only for files)
        """
        if not bucket_name:
            bucket_name = self.bucket_name
        # Use S3 API for listing
        result = self.client.list_artifacts_s3(bucket_name, prefix=prefix, delimiter=delimiter)
        if 'error' in result:
            error_result = {"error": result['error'], "total": 0, "rows": []}
            return str(error_result) if return_as_string else error_result

        files = []

        # Process files at this level (contents)
        for item in result.get('contents', []):
            key = item.get('key', '')
            # Get display name by stripping the prefix
            display_name = key[len(prefix):] if prefix and key.startswith(prefix) else key
            # Skip the folder itself (prefix entry) or empty names
            if not display_name:
                continue
            files.append({
                'name': display_name,
                'size': item.get('size', 0),
                'modified': item.get('lastModified', ''),
                'type': 'file',
                'key': key  # Full key for download link generation
            })

        # Process subfolders (commonPrefixes)
        for prefix_entry in result.get('commonPrefixes', []):
            prefix_str = prefix_entry.get('prefix', '') if isinstance(prefix_entry, dict) else prefix_entry
            # Get display name by stripping the prefix
            subfolder_full = prefix_str.rstrip('/')
            subfolder_name = subfolder_full[len(prefix):] if prefix and subfolder_full.startswith(prefix) else subfolder_full
            if subfolder_name:
                files.append({
                    'name': subfolder_name + '/',
                    'size': 0,
                    'modified': '',
                    'type': 'folder'
                })

        artifacts = {"total": len(files), "rows": files}
        return str(artifacts) if return_as_string else artifacts

    def append(self, artifact_name: str, additional_data: Any, bucket_name: str = None, create_if_missing: bool = True) -> dict:
        """Append data to existing file or create new. Returns dict with filepath or error."""
        if not bucket_name:
            bucket_name = self.bucket_name

        # Use S3 API to check if file exists and get content
        raw_data = self.client.download_artifact_s3(bucket_name, artifact_name)

        # If download returns an error dict, the file doesn't exist or there's an access issue
        if isinstance(raw_data, dict) and raw_data.get('error'):
            # Check if we should create the file if it doesn't exist
            if create_if_missing:
                return self.create(artifact_name, additional_data, bucket_name)
            else:
                return {"error": f"Cannot append to file '{artifact_name}'. {raw_data['error']}"}

        # Get the parsed content
        data = self.get(artifact_name, bucket_name)
        if data == "Could not detect encoding":
            return {"error": data}

        # Append the new data
        data += f'\n{additional_data}' if len(data) > 0 else additional_data
        result = self.client.upload_artifact_s3(bucket_name, artifact_name, data)
        if 'error' in result:
            return {"error": result['error']}
        return {
            "message": "Data appended successfully",
            "filepath": result['filepath'],
            "sanitized_name": result['sanitized_name'],
            "was_sanitized": result['was_sanitized']
        }

    def get_content_bytes(self,
                          artifact_name: str,
                          bucket_name: str = None):
        if not bucket_name:
            bucket_name = self.bucket_name
        # Use S3 API for download
        return self.client.download_artifact_s3(bucket_name, artifact_name)


class SandboxClient:
    def __init__(self,
                 base_url: str,
                 project_id: int,
                 auth_token: str,
                 api_extra_headers: Optional[dict] = None,
                 auth_session: Optional[str] = None,
                 session_cookie_name: Optional[str] = None,
                 **kwargs):

        self.base_url = base_url.rstrip('/')
        self.api_v2_path = '/api/v2'
        self.project_id = project_id
        self.auth_token = auth_token
        self.auth_session = auth_session if not auth_token else None
        self.session_cookie_name = session_cookie_name
        self.headers = {}
        if auth_token:
            self.headers['Authorization'] = f'Bearer {auth_token}'
        if api_extra_headers is not None:
            self.headers.update(api_extra_headers)
        self.app = f'{self.base_url}{self.api_v2_path}/elitea_core/application/prompt_lib/{self.project_id}'
        self.mcp_tools_list = f'{self.base_url}{self.api_v2_path}/elitea_core/tools_list/{self.project_id}'
        self.mcp_tools_call = f'{self.base_url}{self.api_v2_path}/elitea_core/tools_call/{self.project_id}'
        self.application_versions = f'{self.base_url}{self.api_v2_path}/elitea_core/version/prompt_lib/{self.project_id}'
        self.list_apps_url = f'{self.base_url}{self.api_v2_path}/elitea_core/applications/prompt_lib/{self.project_id}'
        self.secrets_url = f'{self.base_url}{self.api_v2_path}/secrets/secret/{self.project_id}'
        self.private_secrets_url = f'{self.base_url}{self.api_v2_path}/secrets/private_secret/{self.project_id}'
        self.artifacts_url = f'{self.base_url}{self.api_v2_path}/artifacts/artifacts/default/{self.project_id}'
        self.artifact_url = f'{self.base_url}{self.api_v2_path}/artifacts/artifact/default/{self.project_id}'
        self.bucket_url = f'{self.base_url}{self.api_v2_path}/artifacts/buckets/{self.project_id}'
        self.s3_url = f'{self.base_url}/artifacts/s3'
        self.auth_user_url = f'{self.base_url}{self.api_v2_path}/auth/user'
        self.model_timeout = kwargs.get('model_timeout', 120)
        # (connect, read) — bounds every outbound call below so a stalled
        # endpoint raises instead of parking the worker forever (#6246).
        self.timeout = kwargs.get('timeout', (5, 30))
        self._session = requests.Session()
        # No PAT: authenticate with the user's session cookie, like the browser does.
        # Scoped to our own host so a redirect elsewhere never carries the cookie along.
        if self.auth_session and self.session_cookie_name:
            base_url_parts = urlparse(self.base_url)
            self._session.cookies.set(
                self.session_cookie_name, self.auth_session,
                domain=base_url_parts.hostname, secure=base_url_parts.scheme == 'https',
            )

    def _request(self, method: str, url: str, **kwargs):
        kwargs.setdefault('timeout', self.timeout)
        return self._session.request(method, url, **kwargs)

    def get_mcp_toolkits(self):
        data = self._request('get', self.mcp_tools_list, headers=self.headers, verify=False).json()
        return data

    def mcp_tool_call(self, params: dict[str, Any]):
        for arg_name, arg_value in params.get('params', {}).get('arguments', {}).items():
            if isinstance(arg_value, list):
                params['params']['arguments'][arg_name] = [
                    item.dict() if hasattr(item, 'dict') and callable(item.dict) else item
                    for item in arg_value
                ]
            elif hasattr(arg_value, 'dict') and callable(arg_value.dict):
                params['params']['arguments'][arg_name] = arg_value.dict()
        response = self._request('post', self.mcp_tools_call, headers=self.headers, json=params, verify=False)
        try:
            return response.json()
        except (ValueError, TypeError):
            return response.text

    def get_app_details(self, application_id: int, project_id: Optional[int] = None):
        url = f'{in_project(self.app, project_id)}/{application_id}'
        data = self._request('get', url, headers=self.headers, verify=False).json()
        return data

    def get_list_of_apps(self):
        apps = []
        limit = 10
        offset = 0
        total_count = None

        while total_count is None or offset < total_count:
            params = {'offset': offset, 'limit': limit}
            resp = self._request('get', self.list_apps_url, headers=self.headers, params=params, verify=False)

            if resp.ok:
                data = resp.json()
                total_count = data.get('total')
                apps.extend([{'name': app['name'], 'id': app['id']} for app in data.get('rows', [])])
                offset += limit
            else:
                break

        return apps

    def get_app_version_details(self, application_id: int, application_version_id: int,
                                project_id: Optional[int] = None) -> dict:
        url = f'{in_project(self.application_versions, project_id)}/{application_id}/{application_version_id}'
        resp = self._request('patch', url, headers=self.headers, verify=False)
        if resp.ok:
            return resp.json()
        logger.error(f'Failed to fetch application version details: {resp.status_code} - {resp.text}.'
                     f' Application ID: {application_id}, Version ID: {application_version_id}')
        raise ApiDetailsRequestError(
            f'Failed to fetch application version details for {application_id}/{application_version_id}.')

    def get_user_data(self) -> Dict[str, Any]:
        """Fetch the currently authenticated user's data."""
        resp = self._request('get', self.auth_user_url, headers=self.headers, verify=False)
        if resp.ok:
            return resp.json()
        logger.error(f'Failed to fetch user data: {resp.status_code} - {resp.text}')
        raise ApiDetailsRequestError(f'Failed to fetch user data with status code {resp.status_code}.')

    def unsecret(self, secret_name: str):
        url = f'{self.secrets_url}/{secret_name}'
        data = self._request('get', url, headers=self.headers, verify=False).json()
        value = data.get('value', None)
        logger.debug(f"Unsecret '{secret_name}': has_value={value is not None}")
        return value

    def get_private_project_secret(self, secret_name: str, default: Any = _UNSET):
        """Read a secret from the executing user's own personal project.

        Unlike `unsecret`, which reads the current (possibly shared) project, this returns a
        per-user value: the same pipeline run by two users resolves two different secrets. The
        owner must have marked the secret as externally accessible; there is deliberately no
        fallback to a same-named secret in the shared project.
        """
        url = f'{self.private_secrets_url}/{quote(str(secret_name), safe="")}'
        response = self._request('get', url, headers=self.headers, verify=False)
        #
        if response.ok:
            value = response.json().get('value', None)
            logger.debug(f"Private secret '{secret_name}': has_value={value is not None}")
            return value
        #
        try:
            reason = response.json().get('error', '')
        except ValueError:
            reason = ''
        #
        if reason == 'no_personal_project':
            error = NoPersonalProject(
                f"Cannot read private secret '{secret_name}': the executing user has no personal"
                " project. Unattended runs (schedules, webhooks) have no user to resolve."
            )
        elif reason == 'not_shared':
            error = PrivateSecretNotShared(
                f"Private secret '{secret_name}' is not shared or does not exist. Create it in"
                " your personal project's secrets and enable 'Allow external access' on it."
            )
        elif reason == 'not_found':
            error = PrivateSecretNotFound(
                f"Private secret '{secret_name}' does not exist in the executing user's"
                " personal project."
            )
        else:
            error = PrivateSecretError(
                f"Cannot read private secret '{secret_name}':"
                f" {response.status_code} {reason or response.reason}"
            )
        #
        if default is not _UNSET:
            logger.warning(f"Private secret '{secret_name}' unavailable, using default: {error}")
            return default
        raise error

    def artifact(self, bucket_name):
        return SandboxArtifact(self, bucket_name)

    def _process_requst(self, data: requests.Response) -> Dict[str, str]:
        if data.status_code == 403:
            return {'error': 'You are not authorized to access this resource'}
        elif data.status_code == 404:
            return {'error': 'Resource not found'}
        elif data.status_code != 200:
            return {
                'error': 'An error occurred while fetching the resource',
                'content': data.text
            }
        else:
            return data.json()

    def bucket_exists(self, bucket_name):
        try:
            resp = self._process_requst(
                self._request('get', f'{self.bucket_url}', params={'with_size': 'false'}, headers=self.headers, verify=False)
            )
            for each in resp.get('rows', []):
                if each['name'] == bucket_name:
                    return True
            return False
        except:
            return False

    def create_bucket(self, bucket_name, expiration_measure='months', expiration_value=1):
        post_data = {
            'name': bucket_name,
            'expiration_measure': expiration_measure,
            'expiration_value': expiration_value
        }
        resp = self._request('post', f'{self.bucket_url}', headers=self.headers, json=post_data, verify=False)
        return self._process_requst(resp)

    def list_artifacts(self, bucket_name: str):
        # Ensure bucket name is lowercase as required by the API
        url = f'{self.artifacts_url}/{bucket_name.lower()}'
        data = self._request('get', url, headers=self.headers, verify=False)
        return self._process_requst(data)

    def create_artifact(self, bucket_name, artifact_name, artifact_data):
        url = f'{self.artifacts_url}/{bucket_name.lower()}'
        data = self._request('post', url, headers=self.headers, files={
            'file': (artifact_name, artifact_data)
        }, verify=False, timeout=(5, 120))
        return self._process_requst(data)

    def download_artifact(self, bucket_name, artifact_name):
        url = f'{self.artifact_url}/{bucket_name.lower()}/{artifact_name}'
        data = self._request('get', url, headers=self.headers, verify=False, timeout=(5, 120))
        if data.status_code == 403:
            return {'error': 'You are not authorized to access this resource'}
        elif data.status_code == 404:
            return {'error': 'Resource not found'}
        elif data.status_code != 200:
            return {
                'error': 'An error occurred while fetching the resource',
                'content': data.content
            }
        return data.content

    def delete_artifact(self, bucket_name, artifact_name):
        url = f'{self.artifact_url}/{bucket_name}'
        data = self._request('delete', url, headers=self.headers, verify=False, params={'filename': quote(artifact_name)})
        return self._process_requst(data)

    # =========================================================================
    # S3-Compatible API Methods (aligned with EliteAClient)
    # =========================================================================

    # S3 error code to user-friendly message mapping
    S3_ERROR_MESSAGES = {
        'NoSuchBucket': "Bucket '{bucket}' does not exist",
        'NoSuchKey': "File '{key}' not found",
        'AccessDenied': "Permission denied for '{resource}'",
        'BucketNotEmpty': "Bucket '{bucket}' is not empty",
        'InvalidBucketName': "Invalid bucket name '{bucket}'",
        'BucketAlreadyExists': "Bucket '{bucket}' already exists",
        'InvalidArgument': "Invalid argument provided",
    }

    def _s3_params(self, **extra) -> dict:
        """Build common S3 query parameters with project_id and JSON format."""
        params = {"project_id": self.project_id, "format": "json"}
        params.update(extra)
        return params

    def _handle_s3_error(self, response: requests.Response, bucket: str = None, key: str = None) -> dict:
        """Convert S3 error response to user-friendly error dict."""
        try:
            error_data = response.json()
            error_code = error_data.get('error', {}).get('code', 'Unknown')
        except (ValueError, TypeError):
            error_code = f"HTTP_{response.status_code}"

        template = self.S3_ERROR_MESSAGES.get(error_code, f"S3 error: {error_code}")
        resource = key or bucket or 'unknown'
        message = template.format(bucket=bucket or 'unknown', key=key or 'unknown', resource=resource)
        return {"error": message, "code": error_code}

    @staticmethod
    def _sanitize_artifact_name(filename: str) -> tuple:
        """Sanitize filename AND all folder path components for safe storage.

        SECURITY: Blocks path traversal attempts and sanitizes each path component.
        Inline version for Pyodide compatibility (no SDK imports).

        Example: 'my folder!/../../file (1).txt' -> 'myfolder/file-1.txt'

        Returns:
            tuple: (sanitized_name, was_modified)
        """
        if not filename or not filename.strip():
            return "unnamed_file", True

        original = filename

        # Block path traversal attempts
        if '..' in filename:
            # Remove all .. components
            filename = '/'.join(part for part in filename.split('/') if part != '..')

        path_obj = Path(filename)
        parts = list(path_obj.parts)

        sanitized_parts = []
        for i, part in enumerate(parts):
            is_last = (i == len(parts) - 1)

            if is_last:
                # Last part: separate name and extension
                name = Path(part).stem
                extension = Path(part).suffix
            else:
                # Folder part: treat entire part as name
                name = part
                extension = ''

            # Whitelist: alphanumeric, underscore, hyphen, space, Unicode letters/digits
            sanitized_name = re.sub(r'[^\w\s-]', '', name, flags=re.UNICODE)
            sanitized_name = re.sub(r'[-\s]+', '-', sanitized_name)
            sanitized_name = sanitized_name.strip('-').strip()

            if not sanitized_name:
                sanitized_name = "file" if is_last else "folder"

            if extension:
                extension = re.sub(r'[^\w.-]', '', extension, flags=re.UNICODE)

            sanitized_parts.append(f"{sanitized_name}{extension}")

        sanitized = '/'.join(sanitized_parts)
        return sanitized, (sanitized != original)

    def list_artifacts_s3(self, bucket_name: str, prefix: str = None, delimiter: str = '/') -> dict:
        """List artifacts via S3 API with optional prefix filtering.

        Args:
            bucket_name: S3 bucket name
            prefix: Filter by key prefix (folder path). If provided, lists only files
                   with keys starting with this prefix.
            delimiter: Character to group common prefixes (default '/' for folder listing).
                      Set to None for recursive listing of all files.

        Returns:
            dict: Response with 'contents' (files) and 'commonPrefixes' (subfolders)
                  or 'error' key if failed.
        """
        url = f"{self.s3_url}/{bucket_name.lower()}"
        params = self._s3_params(**{"list-type": "2"})
        if prefix:
            # Ensure prefix ends with / for folder listing
            params["prefix"] = prefix if prefix.endswith('/') else f"{prefix}/"
        if delimiter:
            params["delimiter"] = delimiter

        response = self._request('get', url, headers=self.headers, params=params, verify=False)

        if response.status_code >= 400:
            return self._handle_s3_error(response, bucket=bucket_name)

        try:
            return response.json()
        except (ValueError, TypeError):
            return {"error": "Invalid response from S3 API", "content": response.text}

    def upload_artifact_s3(self, bucket_name: str, key: str, data: bytes, content_type: str = None) -> dict:
        """Upload artifact via S3 PUT.

        Sanitizes the key (filename) before upload to prevent regex errors during indexing.

        Args:
            bucket_name: S3 bucket name
            key: Full object key including folder path (e.g., 'folder/subfolder/file.txt')
            data: File content as bytes
            content_type: Optional MIME type.

        Returns:
            dict: Response with 'filepath', 'bucket', 'filename', 'sanitized_name', 'was_sanitized' keys or 'error' key.
        """
        # Sanitize filename to prevent regex errors during indexing
        sanitized_key, was_modified = self._sanitize_artifact_name(key)
        if was_modified:
            logger.warning(f"Artifact filename sanitized: '{key}' -> '{sanitized_key}'")

        url = f"{self.s3_url}/{bucket_name.lower()}/{quote(sanitized_key, safe='/')}"
        headers = dict(self.headers)
        if content_type:
            headers['Content-Type'] = content_type

        response = self._request('put', url, headers=headers, data=data,
                               params=self._s3_params(), verify=False, timeout=(5, 120))

        if response.status_code >= 400:
            return self._handle_s3_error(response, bucket=bucket_name, key=sanitized_key)

        return {
            "filepath": f"/{bucket_name}/{sanitized_key}",
            "bucket": bucket_name,
            "filename": sanitized_key,
            "size": len(data) if data else 0,
            "sanitized_name": sanitized_key,
            "was_sanitized": was_modified
        }

    def download_artifact_s3(self, bucket_name: str, key: str) -> Union[bytes, dict]:
        """Download artifact via S3 GET.

        Args:
            bucket_name: S3 bucket name
            key: Full object key including folder path

        Returns:
            bytes: File content if successful
            dict: Error dict with 'error' key if failed
        """
        url = f"{self.s3_url}/{bucket_name.lower()}/{quote(key, safe='/')}"

        response = self._request('get', url, headers=self.headers,
                               params=self._s3_params(), verify=False, timeout=(5, 120))

        if response.status_code >= 400:
            return self._handle_s3_error(response, bucket=bucket_name, key=key)

        return response.content

    def delete_artifact_s3(self, bucket_name: str, key: str) -> dict:
        """Delete artifact via S3 DELETE.

        Args:
            bucket_name: S3 bucket name
            key: Full object key including folder path

        Returns:
            dict: Response with 'success' True or 'error' key.
        """
        url = f"{self.s3_url}/{bucket_name.lower()}/{quote(key, safe='/')}"

        response = self._request('delete', url, headers=self.headers,
                                  params=self._s3_params(), verify=False)

        if response.status_code >= 400:
            return self._handle_s3_error(response, bucket=bucket_name, key=key)

        return {"success": True, "message": f"File '{key}' deleted successfully"}

    def head_artifact_s3(self, bucket_name: str, key: str) -> dict:
        """Check if artifact exists and get metadata via S3 HEAD.

        Args:
            bucket_name: S3 bucket name
            key: Full object key including folder path

        Returns:
            dict: Response with 'exists', 'size', 'lastModified', 'contentType' keys
                  or 'error' key if failed.
        """
        url = f"{self.s3_url}/{bucket_name.lower()}/{quote(key, safe='/')}"

        response = self._request('head', url, headers=self.headers,
                                params=self._s3_params(), verify=False)

        if response.status_code == 404:
            return {"exists": False}

        if response.status_code >= 400:
            return self._handle_s3_error(response, bucket=bucket_name, key=key)

        return {
            "exists": True,
            "size": int(response.headers.get('Content-Length', 0)),
            "lastModified": response.headers.get('Last-Modified', ''),
            "contentType": response.headers.get('Content-Type', ''),
            "etag": response.headers.get('ETag', '').strip('"')
        }


