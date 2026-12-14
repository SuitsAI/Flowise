import express from 'express'
import { submitMcpElicitationHttp } from '../../utils/mcpElicitation'

const router = express.Router()

router.post('/', submitMcpElicitationHttp)

export default router
