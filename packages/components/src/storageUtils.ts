import fs from 'fs'
import path from 'path'
import { Storage } from '@google-cloud/storage'
import { getUserHome } from './utils'
import { StorageProviderFactory, StorageResult, StorageSizeResult, FileInfo } from './storage'

export const addBase64FilesToStorage = async (
    fileBase64: string,
    chatflowid: string,
    fileNames: string[],
    orgId: string
): Promise<StorageResult> => {
    const provider = StorageProviderFactory.getProvider()
    return provider.addBase64FilesToStorage(fileBase64, chatflowid, fileNames, orgId)
}

export const addArrayFilesToStorage = async (
    mime: string,
    bf: Buffer,
    fileName: string,
    fileNames: string[],
    ...paths: string[]
): Promise<StorageResult> => {
    const provider = StorageProviderFactory.getProvider()
    return provider.addArrayFilesToStorage(mime, bf, fileName, fileNames, ...paths)
}

export const addSingleFileToStorage = async (mime: string, bf: Buffer, fileName: string, ...paths: string[]): Promise<StorageResult> => {
    const provider = StorageProviderFactory.getProvider()
    return provider.addSingleFileToStorage(mime, bf, fileName, ...paths)
}

export const getFileFromUpload = async (filePath: string): Promise<Buffer> => {
    const provider = StorageProviderFactory.getProvider()
    return provider.getFileFromUpload(filePath)
}

export const getFileFromStorage = async (file: string, ...paths: string[]): Promise<Buffer> => {
    const provider = StorageProviderFactory.getProvider()
    return provider.getFileFromStorage(file, ...paths)
}

export const getFilesListFromStorage = async (...paths: string[]): Promise<FileInfo[]> => {
    const provider = StorageProviderFactory.getProvider()
    return provider.getFilesListFromStorage(...paths)
}

/**
 * Prepare storage path
 */
export const getStoragePath = (): string => {
    const storagePath = process.env.BLOB_STORAGE_PATH
        ? path.join(process.env.BLOB_STORAGE_PATH)
        : path.join(getUserHome(), '.flowise', 'storage')
    if (!fs.existsSync(storagePath)) {
        fs.mkdirSync(storagePath, { recursive: true })
    }
    return storagePath
}

/**
 * Get the storage type - local or cloud
 */
export const getStorageType = (): string => {
    return process.env.STORAGE_TYPE ? process.env.STORAGE_TYPE : 'local'
}

export const removeFilesFromStorage = async (...paths: string[]): Promise<StorageSizeResult> => {
    const provider = StorageProviderFactory.getProvider()
    return provider.removeFilesFromStorage(...paths)
}

export const removeSpecificFileFromUpload = async (filePath: string): Promise<void> => {
    const provider = StorageProviderFactory.getProvider()
    return provider.removeSpecificFileFromUpload(filePath)
}

export const removeSpecificFileFromStorage = async (...paths: string[]): Promise<StorageSizeResult> => {
    const provider = StorageProviderFactory.getProvider()
    return provider.removeSpecificFileFromStorage(...paths)
}

export const removeFolderFromStorage = async (...paths: string[]): Promise<StorageSizeResult> => {
    const provider = StorageProviderFactory.getProvider()
    return provider.removeFolderFromStorage(...paths)
}

export const streamStorageFile = async (
    chatflowId: string,
    chatId: string,
    fileName: string,
    orgId: string
): Promise<fs.ReadStream | Buffer | undefined> => {
    const provider = StorageProviderFactory.getProvider()
    return provider.streamStorageFile(chatflowId, chatId, fileName, orgId)
}

/**
 * Get the total storage size for an organization (unified across all providers)
 */
export const getStorageSize = async (orgId: string): Promise<number> => {
    const provider = StorageProviderFactory.getProvider()
    return provider.getStorageSize(orgId)
}

export const getGcsClient = () => {
    const bucketName = process.env.GOOGLE_CLOUD_STORAGE_BUCKET_NAME
    if (!bucketName) {
        throw new Error('GOOGLE_CLOUD_STORAGE_BUCKET_NAME env variable is required')
    }
    const keyFilename = process.env.GOOGLE_CLOUD_STORAGE_CREDENTIAL
    const projectId = process.env.GOOGLE_CLOUD_STORAGE_PROJ_ID
    const storage = new Storage({ ...(keyFilename ? { keyFilename } : {}), ...(projectId ? { projectId } : {}) })
    const bucket = storage.bucket(bucketName)
    return { storage, bucket }
}

const CONVERSATION_ID_PATTERN = /^[A-Za-z0-9][A-Za-z0-9._-]*$/

const conversationFileMime = (fileName: string): string => {
    const ext = fileName.slice(fileName.lastIndexOf('.')).toLowerCase()
    const mimeByExt: Record<string, string> = {
        '.png': 'image/png',
        '.jpg': 'image/jpeg',
        '.jpeg': 'image/jpeg',
        '.gif': 'image/gif',
        '.webp': 'image/webp',
        '.svg': 'image/svg+xml',
        '.csv': 'text/csv',
        '.json': 'application/json',
        '.html': 'text/html',
        '.htm': 'text/html',
        '.txt': 'text/plain',
        '.pdf': 'application/pdf',
        '.xlsx': 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        '.xls': 'application/vnd.ms-excel'
    }
    return mimeByExt[ext] ?? 'application/octet-stream'
}

const safeGeneratedRelativePath = (fileName: string): string | undefined => {
    const value = fileName.trim()
    if (!value || value.includes('\0') || value.includes('\\') || value.startsWith('/')) return undefined
    const parts = value.split('/')
    if (parts.some((part) => !part || part === '.' || part === '..')) return undefined
    return parts.join('/')
}

/**
 * Stream a file that already lives in the conversation folder: `{conversationId}/generated/{fileName}`.
 */
export const streamConversationGeneratedFile = async (conversationId: string, fileName: string) => {
    if (!CONVERSATION_ID_PATTERN.test(conversationId) || conversationId.includes('..')) {
        throw new Error('Invalid conversation id')
    }
    const relativePath = safeGeneratedRelativePath(fileName)
    if (!relativePath) {
        throw new Error('Invalid file name')
    }
    if (getStorageType() !== 'gcs') {
        throw new Error('Conversation files are available when storage type is gcs')
    }

    const { bucket } = getGcsClient()
    const objectPath = `${conversationId}/generated/${relativePath}`
    const file = bucket.file(objectPath)
    const [exists] = await file.exists()
    if (!exists) {
        throw new Error(`File ${relativePath} not found`)
    }

    return {
        stream: file.createReadStream(),
        contentType: conversationFileMime(relativePath),
        downloadName: relativePath.split('/').pop() as string
    }
}
