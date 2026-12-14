import { useMemo, useState } from 'react'
import PropTypes from 'prop-types'
import {
    Box,
    Button,
    Checkbox,
    FormControl,
    FormControlLabel,
    FormHelperText,
    MenuItem,
    TextField,
    Typography
} from '@mui/material'

function choiceOptions(field) {
    if (Array.isArray(field?.enum)) {
        return field.enum.map((value, index) => ({
            value,
            label: field.enumNames?.[index] || value
        }))
    }
    if (Array.isArray(field?.oneOf)) {
        return field.oneOf.map((option) => ({ value: option.const, label: option.title || option.const }))
    }
    if (Array.isArray(field?.items?.enum)) {
        return field.items.enum.map((value) => ({ value, label: value }))
    }
    if (Array.isArray(field?.items?.anyOf)) {
        return field.items.anyOf.map((option) => ({ value: option.const, label: option.title || option.const }))
    }
    return null
}

function initialValues(schema) {
    const values = {}
    Object.entries(schema?.properties || {}).forEach(([key, field]) => {
        if (field.default !== undefined) values[key] = field.default
        else if (field.type === 'boolean') values[key] = false
        else if (field.type === 'array') values[key] = []
        else values[key] = ''
    })
    return values
}

function inputType(field) {
    if (field.type === 'number' || field.type === 'integer') return 'number'
    if (field.format === 'email') return 'email'
    if (field.format === 'uri') return 'url'
    if (field.format === 'date') return 'date'
    if (field.format === 'date-time') return 'datetime-local'
    return 'text'
}

function collectContent(schema, values) {
    const content = {}
    const required = new Set(schema?.required || [])
    for (const [key, field] of Object.entries(schema?.properties || {})) {
        const label = field.title || key
        const value = values[key]
        if (field.type === 'boolean') {
            content[key] = Boolean(value)
            continue
        }
        if (field.type === 'array') {
            const selected = Array.isArray(value) ? value : []
            if (selected.length === 0 && required.has(key)) return { error: `${label} is required` }
            if (selected.length > 0) content[key] = selected
            continue
        }
        if (value === '' || value === undefined || value === null) {
            if (required.has(key)) return { error: `${label} is required` }
            continue
        }
        if (field.type === 'number' || field.type === 'integer') {
            const number = field.type === 'integer' ? parseInt(value, 10) : Number(value)
            if (!Number.isFinite(number)) return { error: `${label} must be a number` }
            content[key] = number
            continue
        }
        content[key] = String(value)
    }
    return { content }
}

const McpElicitationForm = ({ request, onSubmit }) => {
    const schema = request?.requestedSchema
    const properties = useMemo(() => Object.entries(schema?.properties || {}), [schema])
    const [values, setValues] = useState(() => initialValues(schema))
    const [error, setError] = useState('')
    const [submitting, setSubmitting] = useState(false)
    const required = new Set(schema?.required || [])

    const update = (key, value) => {
        setValues((current) => ({ ...current, [key]: value }))
    }

    const submit = async (action) => {
        setError('')
        let content
        if (action === 'accept') {
            const collected = collectContent(schema, values)
            if (collected.error) {
                setError(collected.error)
                return
            }
            content = collected.content
        }
        setSubmitting(true)
        try {
            await onSubmit(action, content)
        } catch (submitError) {
            setError(submitError?.response?.data?.message || 'Could not submit the form')
            setSubmitting(false)
        }
    }

    return (
        <Box
            sx={{
                width: '100%',
                maxHeight: '40vh',
                overflow: 'auto',
                mb: 1.5,
                p: 2,
                border: '1px solid',
                borderColor: 'divider',
                borderRadius: 2
            }}
        >
            <Typography variant='subtitle1' sx={{ mb: 1, whiteSpace: 'pre-wrap' }}>
                {request.message}
            </Typography>
            {properties.map(([key, field]) => {
                const label = field.title || key
                const options = choiceOptions(field)
                if (field.type === 'boolean') {
                    return (
                        <Box key={key}>
                            <FormControlLabel
                                control={
                                    <Checkbox checked={Boolean(values[key])} onChange={(event) => update(key, event.target.checked)} />
                                }
                                label={label}
                            />
                            {field.description && <FormHelperText sx={{ ml: 0, mt: -0.5 }}>{field.description}</FormHelperText>}
                        </Box>
                    )
                }
                if (field.type === 'array' && options) {
                    return (
                        <FormControl key={key} component='fieldset' sx={{ display: 'block', mt: 1 }}>
                            <Typography variant='body2'>{required.has(key) ? `${label} *` : label}</Typography>
                            {field.description && <FormHelperText sx={{ ml: 0 }}>{field.description}</FormHelperText>}
                            {options.map((option) => (
                                <FormControlLabel
                                    key={option.value}
                                    control={
                                        <Checkbox
                                            checked={Array.isArray(values[key]) && values[key].includes(option.value)}
                                            onChange={(event) => {
                                                const current = Array.isArray(values[key]) ? values[key] : []
                                                update(
                                                    key,
                                                    event.target.checked
                                                        ? [...current, option.value]
                                                        : current.filter((item) => item !== option.value)
                                                )
                                            }}
                                        />
                                    }
                                    label={option.label}
                                />
                            ))}
                        </FormControl>
                    )
                }
                return (
                    <TextField
                        key={key}
                        select={Boolean(options)}
                        fullWidth
                        margin='dense'
                        label={label}
                        required={required.has(key)}
                        helperText={field.description || ''}
                        type={options ? undefined : inputType(field)}
                        value={values[key] ?? ''}
                        onChange={(event) => update(key, event.target.value)}
                        inputProps={{
                            min: field.minimum,
                            max: field.maximum,
                            minLength: field.minLength,
                            maxLength: field.maxLength,
                            step: field.type === 'integer' ? 1 : 'any'
                        }}
                        multiline={!options && field.type !== 'number' && field.type !== 'integer' && (field.maxLength ?? 200) > 120}
                    >
                        {options && <MenuItem value=''>Select</MenuItem>}
                        {options &&
                            options.map((option) => (
                                <MenuItem key={option.value} value={option.value}>
                                    {option.label}
                                </MenuItem>
                            ))}
                    </TextField>
                )
            })}
            {error && (
                <Typography variant='body2' color='error' sx={{ mt: 1 }}>
                    {error}
                </Typography>
            )}
            <Box sx={{ display: 'flex', gap: 1, mt: 1.5 }}>
                <Button variant='contained' disabled={submitting} onClick={() => submit('accept')}>
                    Submit
                </Button>
                <Button variant='outlined' disabled={submitting} onClick={() => submit('decline')}>
                    Decline
                </Button>
                <Button disabled={submitting} onClick={() => submit('cancel')}>
                    Cancel
                </Button>
            </Box>
        </Box>
    )
}

McpElicitationForm.propTypes = {
    request: PropTypes.shape({
        elicitId: PropTypes.string,
        message: PropTypes.string,
        requestedSchema: PropTypes.object
    }).isRequired,
    onSubmit: PropTypes.func.isRequired
}

export default McpElicitationForm
