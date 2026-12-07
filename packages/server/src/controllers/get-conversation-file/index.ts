import { NextFunction, Request, Response } from 'express'
import contentDisposition from 'content-disposition'
import { StatusCodes } from 'http-status-codes'
import { streamConversationGeneratedFile } from 'flowise-components'
import { InternalFlowiseError } from '../../errors/internalFlowiseError'

const streamConversationFile = async (req: Request, res: Response, next: NextFunction) => {
    try {
        const conversationId = req.query.conversationId as string
        const fileName = req.query.fileName as string
        if (!conversationId || !fileName) {
            throw new InternalFlowiseError(StatusCodes.BAD_REQUEST, 'conversationId and fileName are required')
        }

        const download = req.query.download === 'true'
        const file = await streamConversationGeneratedFile(conversationId, fileName)
        res.setHeader('Content-Type', file.contentType)
        res.setHeader('Content-Disposition', contentDisposition(file.downloadName, { type: download ? 'attachment' : 'inline' }))
        file.stream.on('error', (error) => next(error))
        file.stream.pipe(res)
    } catch (error) {
        if (error instanceof Error && error.message === 'Invalid conversation id') {
            return next(new InternalFlowiseError(StatusCodes.BAD_REQUEST, error.message))
        }
        if (error instanceof Error && error.message === 'Invalid file name') {
            return next(new InternalFlowiseError(StatusCodes.BAD_REQUEST, error.message))
        }
        if (error instanceof Error && error.message.endsWith('not found')) {
            return next(new InternalFlowiseError(StatusCodes.NOT_FOUND, error.message))
        }
        next(error)
    }
}

export default {
    streamConversationFile
}
