import { Queue, Worker, Job, QueueEvents, RedisOptions, KeepJobs } from 'bullmq'
import { v4 as uuidv4 } from 'uuid'
import logger from '../utils/logger'

const QUEUE_REDIS_EVENT_STREAM_MAX_LEN = process.env.QUEUE_REDIS_EVENT_STREAM_MAX_LEN
    ? parseInt(process.env.QUEUE_REDIS_EVENT_STREAM_MAX_LEN)
    : 10000
const WORKER_CONCURRENCY = process.env.WORKER_CONCURRENCY ? parseInt(process.env.WORKER_CONCURRENCY) : 100000
const REMOVE_ON_AGE = process.env.REMOVE_ON_AGE ? parseInt(process.env.REMOVE_ON_AGE) : -1
const REMOVE_ON_COUNT = process.env.REMOVE_ON_COUNT ? parseInt(process.env.REMOVE_ON_COUNT) : -1
const QUEUE_JOB_POLL_INTERVAL_MS = process.env.QUEUE_JOB_POLL_INTERVAL_MS ? parseInt(process.env.QUEUE_JOB_POLL_INTERVAL_MS) : 5000

export abstract class BaseQueue {
    protected queue: Queue
    protected queueEvents: QueueEvents
    protected connection: RedisOptions
    private worker: Worker

    constructor(queueName: string, connection: RedisOptions) {
        this.connection = connection
        this.queue = new Queue(queueName, {
            connection: this.connection,
            streams: { events: { maxLen: QUEUE_REDIS_EVENT_STREAM_MAX_LEN } }
        })
        this.queueEvents = new QueueEvents(queueName, { connection: this.connection })
    }

    abstract processJob(data: any): Promise<any>

    abstract getQueueName(): string

    abstract getQueue(): Queue

    public getWorker(): Worker {
        return this.worker
    }

    public async addJob(jobData: any): Promise<Job> {
        const jobId = jobData.id || uuidv4()

        let removeOnFail: number | boolean | KeepJobs | undefined = true
        let removeOnComplete: number | boolean | KeepJobs | undefined = undefined

        // Only override removal options if age or count is specified
        if (REMOVE_ON_AGE !== -1 || REMOVE_ON_COUNT !== -1) {
            const keepJobObj: KeepJobs = {}
            if (REMOVE_ON_AGE !== -1) {
                keepJobObj.age = REMOVE_ON_AGE
            }
            if (REMOVE_ON_COUNT !== -1) {
                keepJobObj.count = REMOVE_ON_COUNT
            }
            removeOnFail = keepJobObj
            removeOnComplete = keepJobObj
        }

        return await this.queue.add(jobId, jobData, { removeOnFail, removeOnComplete })
    }

    public createWorker(concurrency: number = WORKER_CONCURRENCY): Worker {
        try {
            this.worker = new Worker(
                this.queue.name,
                async (job: Job) => {
                    const start = new Date().getTime()
                    logger.info(`[BaseQueue] Processing job ${job.id} in ${this.queue.name} at ${new Date().toISOString()}`)
                    try {
                        const result = await this.processJob(job.data)
                        const end = new Date().getTime()
                        logger.info(
                            `[BaseQueue] Completed job ${job.id} in ${this.queue.name} at ${new Date().toISOString()} (${end - start}ms)`
                        )
                        return result
                    } catch (error) {
                        const end = new Date().getTime()
                        logger.error(
                            `[BaseQueue] Job ${job.id} failed in ${this.queue.name} at ${new Date().toISOString()} (${end - start}ms):`,
                            { error }
                        )
                        throw error
                    }
                },
                {
                    connection: this.connection,
                    concurrency
                }
            )

            // Add error listeners to the worker
            this.worker.on('error', (err) => {
                logger.error(`[BaseQueue] Worker error for queue "${this.queue.name}":`, { error: err })
            })

            this.worker.on('closed', () => {
                logger.info(`[BaseQueue] Worker closed for queue "${this.queue.name}"`)
            })

            this.worker.on('failed', (job, err) => {
                logger.error(`[BaseQueue] Worker job ${job?.id} failed in queue "${this.queue.name}":`, { error: err })
            })

            logger.info(`[BaseQueue] Worker created successfully for queue "${this.queue.name}"`)
            return this.worker
        } catch (error) {
            logger.error(`[BaseQueue] Failed to create worker for queue "${this.queue.name}":`, { error })
            throw error
        }
    }

    public async getJobs(): Promise<Job[]> {
        return await this.queue.getJobs()
    }

    public async getJobCounts(): Promise<{ [index: string]: number }> {
        return await this.queue.getJobCounts()
    }

    public async getJobByName(jobName: string): Promise<Job> {
        const jobs = await this.queue.getJobs()
        const job = jobs.find((job) => job.name === jobName)
        if (!job) throw new Error(`Job name ${jobName} not found`)
        return job
    }

    public getQueueEvents(): QueueEvents {
        return this.queueEvents
    }

    /**
     * Resolves with the job's return value. Unlike job.waitUntilFinished, it also polls the job state,
     * because QueueEvents can miss the completion event when its Redis stream connection drops.
     */
    public async waitForJob(job: Job): Promise<any> {
        const jobId = job.id as string
        const completedEvent = `completed:${jobId}`
        const failedEvent = `failed:${jobId}`
        let settled = false
        let timer: NodeJS.Timeout | undefined
        let onCompleted: (args: { returnvalue: any }) => void = () => undefined
        let onFailed: (args: { failedReason: string }) => void = () => undefined

        try {
            return await new Promise((resolve, reject) => {
                const finish = (fn: () => void) => {
                    if (settled) return
                    settled = true
                    fn()
                }
                onCompleted = ({ returnvalue }) => finish(() => resolve(returnvalue))
                onFailed = ({ failedReason }) => finish(() => reject(new Error(failedReason)))
                this.queueEvents.on(completedEvent as any, onCompleted)
                this.queueEvents.on(failedEvent as any, onFailed)

                const poll = async () => {
                    if (settled) return
                    try {
                        const state = await this.queue.getJobState(jobId)
                        if (state === 'completed') {
                            const finishedJob = await Job.fromId(this.queue, jobId)
                            if (finishedJob && !settled) {
                                logger.warn(`[BaseQueue] Job ${jobId} in ${this.queue.name} completed without a completion event`)
                            }
                            return finish(() => resolve(finishedJob?.returnvalue))
                        }
                        if (state === 'failed') {
                            const failedJob = await Job.fromId(this.queue, jobId)
                            return finish(() => reject(new Error(failedJob?.failedReason || `Job ${jobId} failed`)))
                        }
                        if (state === 'unknown') {
                            return finish(() => reject(new Error(`Job ${jobId} no longer exists in ${this.queue.name}`)))
                        }
                    } catch (error) {
                        logger.warn(`[BaseQueue] Failed to poll job ${jobId} in ${this.queue.name}:`, { error })
                    }
                    if (!settled) timer = setTimeout(poll, QUEUE_JOB_POLL_INTERVAL_MS)
                }
                void poll()
            })
        } finally {
            settled = true
            clearTimeout(timer)
            this.queueEvents.removeListener(completedEvent as any, onCompleted)
            this.queueEvents.removeListener(failedEvent as any, onFailed)
        }
    }

    public async clearQueue(): Promise<void> {
        await this.queue.obliterate({ force: true })
    }
}
