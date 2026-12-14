import { coerceElicitationContent } from './elicitation'

const schema = {
    type: 'object' as const,
    properties: {
        name: { type: 'string', title: 'Name', minLength: 1 },
        seats: { type: 'integer', title: 'Seats', minimum: 1, maximum: 4 },
        notify: { type: 'boolean', title: 'Notify' },
        role: { type: 'string', title: 'Role', enum: ['admin', 'user'], enumNames: ['Admin', 'User'] },
        tags: { type: 'array', title: 'Tags', items: { type: 'string', enum: ['a', 'b'] }, minItems: 1 }
    },
    required: ['name', 'seats', 'role', 'tags']
}

describe('coerceElicitationContent', () => {
    it('keeps values that match the form schema', () => {
        const result = coerceElicitationContent(schema, {
            name: 'Ada',
            seats: 2,
            notify: false,
            role: 'admin',
            tags: ['a'],
            ignored: 'nope'
        })
        expect(result).toEqual({
            ok: true,
            content: { name: 'Ada', seats: 2, notify: false, role: 'admin', tags: ['a'] }
        })
    })

    it('rejects a missing required field and an invalid choice', () => {
        expect(coerceElicitationContent(schema, { seats: 2, role: 'admin', tags: ['a'] })).toEqual({
            ok: false,
            error: 'Name is required'
        })
        expect(coerceElicitationContent(schema, { name: 'Ada', seats: 2, role: 'owner', tags: ['a'] })).toEqual({
            ok: false,
            error: 'Role must be one of the listed choices'
        })
    })
})