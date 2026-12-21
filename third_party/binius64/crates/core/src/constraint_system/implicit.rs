//! The flat word constraint system represented as consecutive runs of templates.
//! No serialization or peer-controlled changes to the model's circuit shape.
use super::{ConstraintSystem, ShiftedValueIndex, ValueIndex, ValueSegment, ZeroConstraint};
use crate::Word;
use std::sync::Arc;

pub trait RowCounts {
    fn row_counts(&self) -> [usize; 4];
    fn n_zero_constraints(&self) -> usize {
        self.row_counts()[0]
    }
    fn n_and_constraints(&self) -> usize {
        self.row_counts()[1]
    }
    fn n_imul_constraints(&self) -> usize {
        self.row_counts()[2]
    }
    fn n_bmul_constraints(&self) -> usize {
        self.row_counts()[3]
    }
    fn log_zero_constraints(&self) -> Option<usize> {
        row_log(self.n_zero_constraints())
    }
    fn log_and_constraints(&self) -> Option<usize> {
        row_log(self.n_and_constraints())
    }
    fn log_imul_constraints(&self) -> Option<usize> {
        row_log(self.n_imul_constraints())
    }
    fn log_bmul_constraints(&self) -> Option<usize> {
        row_log(self.n_bmul_constraints())
    }
}

fn row_log(n: usize) -> Option<usize> {
    (n != 0).then(|| (usize::BITS - (n - 1).leading_zeros()) as usize)
}

impl RowCounts for ConstraintSystem {
    fn row_counts(&self) -> [usize; 4] {
        [
            self.zero_constraints.len(),
            self.and_constraints.len(),
            self.imul_constraints.len(),
            self.bmul_constraints.len(),
        ]
    }
}

#[derive(Debug, Clone)]
pub struct Family {
    pub template: Arc<ConstraintSystem>,
    pub instances: usize,
    constants: Vec<ValueIndex>,
    ports: Arc<[ValueIndex]>,
    private_start: usize,
}

impl Family {
    pub fn new(
        template: Arc<ConstraintSystem>,
        instances: usize,
        constants: Vec<ValueIndex>,
        ports: Arc<[ValueIndex]>,
        private_start: usize,
    ) -> Self {
        Self {
            template,
            instances,
            constants,
            ports,
            private_start,
        }
    }

    #[inline(always)]
    pub fn resolve(&self, instance: usize, index: ValueIndex) -> ValueIndex {
        let i = index.index() as usize;
        debug_assert!(instance < self.instances);
        match index.segment() {
            ValueSegment::Constant => self.constants[i],
            ValueSegment::InOut => self.ports[instance * self.template.n_inout + i],
            ValueSegment::Private => ValueIndex::private(
                (self.private_start + instance * self.template.n_private + i) as u32,
            ),
            ValueSegment::Scratch => unreachable!("a validated template cannot reference scratch"),
        }
    }
}

// A fixed-size public dictionary for the sixteen non-overlapping nibbles
// of a word. Each nonzero nibble needs exactly one dictionary reference.
const DICTIONARY_LEN: usize = 15 * (Word::BITS / 4);

fn dictionary() -> Vec<Word> {
    (0..DICTIONARY_LEN)
        .map(|i| Word(((i % 15 + 1) as u64) << (4 * (i / 15))))
        .collect()
}

fn literal_terms(i: usize, word: Word) -> impl Iterator<Item = ValueIndex> {
    let nibbles = (0..Word::BITS / 4).filter_map(move |pos| {
        let digit = ((word.0 >> (4 * pos)) & 15) as usize;
        (digit != 0).then(|| ValueIndex::constant((pos * 15 + digit - 1) as u32))
    });
    std::iter::once(ValueIndex::private(i as u32)).chain(nibbles)
}

#[derive(Debug, Clone)]
pub struct Implicit {
    pub header: ConstraintSystem,
    pub families: Vec<Family>,
    pub counts: [usize; 4],
    // Empty for ordinary systems. Otherwise family 1 binds these words
    // in the private prefix using the dictionary in the public header.
    literals: Arc<[Word]>,
}

impl RowCounts for Implicit {
    fn row_counts(&self) -> [usize; 4] {
        self.counts
    }
}

impl Implicit {
    /// Local aggregate budget. The serializable ConstraintSystem and every
    /// single template keep their original, smaller validation limit.
    pub const MAX_TRACE_WORDS: usize = 1 << 29;

    pub fn new(header: ConstraintSystem, families: Vec<Family>) -> Self {
        let counts = Self::count(&families);
        Self {
            header,
            families,
            counts,
            literals: Arc::default(),
        }
    }

    /// Move a large fixed table into constrained witness words. Keep the
    /// original templates shared and move only their absolute addresses.
    /// The caller inserts the returned layout's literals immediately after
    /// the single control instance, before the repeated private runs.
    pub fn bind_literals(mut self) -> Result<Self, &'static str> {
        if self.header.n_const() <= DICTIONARY_LEN {
            return Ok(self);
        }
        self.validate()?;
        let control = &self.families[0];
        let count = self.header.n_const();
        let start = control.private_start + control.template.n_private;
        if control.instances != 1
            || count > ConstraintSystem::MAX_VALUES_PER_SEGMENT
            || count > Self::MAX_TRACE_WORDS - self.header.n_private
        {
            return Err("invalid literal binding layout");
        }
        let remap = |index: ValueIndex| match index.segment() {
            ValueSegment::Constant => ValueIndex::private(start as u32 + index.index()),
            ValueSegment::Private if index.index() as usize >= start => {
                ValueIndex::private(count as u32 + index.index())
            }
            _ => index,
        };
        for (i, family) in self.families.iter_mut().enumerate() {
            if i != 0 {
                family.private_start += count;
            }
            for index in &mut family.constants {
                *index = remap(*index);
            }
            // Most port arrays refer only to the original control words.
            if family.ports.iter().any(|&idx| remap(idx) != idx) {
                for index in Arc::make_mut(&mut family.ports) {
                    *index = remap(*index);
                }
            }
        }
        self.header.n_private += count;
        self.literals = std::mem::replace(&mut self.header.constants, dictionary()).into();
        let table = ConstraintSystem {
            constants: self.header.constants.clone(),
            n_inout: 0,
            n_private: count,
            zero_constraints: self
                .literals
                .iter()
                .enumerate()
                .map(|(i, &word)| ZeroConstraint::plain(literal_terms(i, word)))
                .collect(),
            and_constraints: vec![],
            imul_constraints: vec![],
            bmul_constraints: vec![],
        };
        let fixed = (0..DICTIONARY_LEN as u32)
            .map(ValueIndex::constant)
            .collect();
        self.families.insert(
            1,
            Family::new(Arc::new(table), 1, fixed, Arc::default(), start),
        );
        self.counts = Self::count(&self.families);
        self.validate()?;
        Ok(self)
    }

    /// Canonical witness words for the optional second family.
    pub fn literals(&self) -> &[Word] {
        &self.literals
    }

    /// Check every constant alias, also on the shared key projection where
    /// local private operands have been removed from repeated templates.
    pub fn validate_constant_bindings(&self) -> Result<(), &'static str> {
        let mut base = None;
        if !self.literals.is_empty() {
            let fixed = self.families.get(1).ok_or("missing literal family")?;
            let first = &self.families[0];
            let t = &fixed.template;
            let count = self.literals.len();
            if first.instances != 1
                || fixed.instances != 1
                || first.private_start.checked_add(first.template.n_private)
                    != Some(fixed.private_start)
                || fixed
                    .private_start
                    .checked_add(count)
                    .is_none_or(|n| n > self.header.n_private)
                || t.n_private != count
                || t.n_inout != 0
                || !fixed.ports.is_empty()
                || t.row_counts() != [count, 0, 0, 0]
                || self.header.constants != dictionary()
                || t.constants != self.header.constants
                || !fixed
                    .constants
                    .iter()
                    .copied()
                    .eq((0..DICTIONARY_LEN as u32).map(ValueIndex::constant))
            {
                return Err("invalid literal family");
            }
            for (i, (row, &word)) in t
                .zero_constraints
                .iter()
                .zip(self.literals.iter())
                .enumerate()
            {
                if !row
                    .val()
                    .iter()
                    .copied()
                    .eq(literal_terms(i, word).map(ShiftedValueIndex::plain))
                {
                    return Err("invalid literal equation");
                }
            }
            base = Some(fixed.private_start);
        }
        for (i, family) in self.families.iter().enumerate() {
            if family.constants.len() != family.template.n_const() {
                return Err("wrong implicit constant count");
            }
            for (&index, word) in family.constants.iter().zip(&family.template.constants) {
                let offset = index.index() as usize;
                let expected = match (base, index.segment()) {
                    (Some(start), ValueSegment::Private) if i != 1 => {
                        offset.checked_sub(start).and_then(|j| self.literals.get(j))
                    }
                    (_, ValueSegment::Constant) if base.is_none() || i == 1 => {
                        self.header.constants.get(offset)
                    }
                    _ => None,
                };
                if expected != Some(word) {
                    return Err("wrong implicit constant");
                }
            }
        }
        Ok(())
    }

    fn count(families: &[Family]) -> [usize; 4] {
        let mut counts = [0usize; 4];
        for family in families {
            for (count, n) in counts.iter_mut().zip(family.template.row_counts()) {
                *count = count.saturating_add(family.instances.saturating_mul(n));
            }
        }
        counts
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        let header = &self.header;
        // This header is constructed locally and has no operand vectors.
        // Large sizes must follow from a contiguous run of bounded templates.
        if header.n_private > Self::MAX_TRACE_WORDS
            || header.n_inout > ConstraintSystem::MAX_VALUES_PER_SEGMENT
            || header.n_const() > ValueIndex::SEGMENT_CAPACITY as usize
        {
            return Err("invalid implicit header");
        }
        if header.row_counts() != [0; 4]
            || self.families.is_empty()
            || Self::count(&self.families) != self.counts
            || self.counts.iter().any(|&n| n > u32::MAX as usize)
        {
            return Err("invalid implicit row counts");
        }
        let mut end = 0;
        let mut references = 0usize;
        for family in &self.families {
            let template = &family.template;
            template
                .validate()
                .map_err(|_| "invalid implicit template")?;
            // KeyCollection stores references in u32-indexed arrays. Count terms
            // on the templates so oversize inputs fail before scatter allocation.
            let per_instance = template
                .zero_constraints
                .iter()
                .flat_map(|row| &row.0)
                .chain(template.and_constraints.iter().flat_map(|row| &row.0))
                .chain(template.imul_constraints.iter().flat_map(|row| &row.0))
                .chain(template.bmul_constraints.iter().flat_map(|row| &row.0))
                .map(Vec::len)
                .sum::<usize>();
            references = references.saturating_add(per_instance.saturating_mul(family.instances));
            if references > u32::MAX as usize {
                return Err("implicit reference count exceeds shift key budget");
            }
            let size = family
                .instances
                .checked_mul(template.n_private)
                .ok_or("private length overflow")?;
            if family.instances == 0
                || family.constants.len() != template.n_const()
                || family.instances.checked_mul(template.n_inout) != Some(family.ports.len())
                || family.private_start < end
                || (header.n_private > ConstraintSystem::MAX_VALUES_PER_SEGMENT
                    && (if end == 0 {
                        family.private_start > family.template.n_inout
                    } else {
                        family.private_start != end
                    }))
                || family.ports.iter().any(|&index| {
                    index.segment() == ValueSegment::Scratch
                        || index.index() as usize >= header.segment_len(index.segment())
                })
            {
                return Err("invalid implicit family");
            }
            end = family
                .private_start
                .checked_add(size)
                .ok_or("private index overflow")?;
            if end > header.n_private {
                return Err("implicit row outside witness");
            }
        }
        if header.n_private > ConstraintSystem::MAX_VALUES_PER_SEGMENT && end != header.n_private {
            return Err("unaccounted aggregate words");
        }
        self.validate_constant_bindings()
    }
}
