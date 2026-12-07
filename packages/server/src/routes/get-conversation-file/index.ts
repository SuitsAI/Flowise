import express from 'express'
import getConversationFileController from '../../controllers/get-conversation-file'
const router = express.Router()

router.get('/', getConversationFileController.streamConversationFile)

export default router
