import client from './client'

const sendMessageAndGetPrediction = (id, input) => client.post(`/internal-prediction/${id}`, input)
const sendMessageAndStreamPrediction = (id, input) => client.post(`/internal-prediction/stream/${id}`, input)
const sendMessageAndGetPredictionPublic = (id, input) => client.post(`/prediction/${id}`, input)
const submitMcpElicitation = (body) => client.post('/mcp-elicitation', body)

export default {
    sendMessageAndGetPrediction,
    sendMessageAndStreamPrediction,
    sendMessageAndGetPredictionPublic,
    submitMcpElicitation
}
