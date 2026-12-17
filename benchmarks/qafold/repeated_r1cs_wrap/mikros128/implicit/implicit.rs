//! The flat word constraint system represented as consecutive runs of templates.
//! No serialization or peer-controlled changes to the model's circuit shape.
use super::{ConstraintSystem, ValueIndex, ValueSegment};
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

#[derive(Debug, Clone)]
pub struct Implicit {
    pub header: ConstraintSystem,
    pub families: Vec<Family>,
    pub counts: [usize; 4],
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
        }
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
            for (&index, word) in family.constants.iter().zip(&template.constants) {
                if index.segment() != ValueSegment::Constant
                    || header.constants.get(index.index() as usize) != Some(word)
                {
                    return Err("wrong implicit constant");
                }
            }
        }
        if header.n_private > ConstraintSystem::MAX_VALUES_PER_SEGMENT && end != header.n_private {
            return Err("unaccounted aggregate words");
        }
        Ok(())
    }
}
