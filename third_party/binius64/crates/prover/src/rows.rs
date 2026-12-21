//! Read a dense relation or its repeated templates in exactly the same row order.

use binius_core::constraint_system::{
	ConstraintSystem, ValueIndex,
	implicit::{Family, Implicit, RowCounts},
};

/// One run of equal-shaped instances. A dense system has one identity-mapped run.
#[derive(Clone, Copy)]
pub(crate) struct Block<'a> {
	pub template: &'a ConstraintSystem,
	pub instances: usize,
	family: Option<&'a Family>,
}

impl Block<'_> {
	#[inline]
	pub fn resolve(self, instance: usize, index: ValueIndex) -> ValueIndex {
		match self.family {
			None => index,
			Some(family) => family.resolve(instance, index),
		}
	}
}

pub(crate) trait Rows: RowCounts + Sync {
	fn header(&self) -> &ConstraintSystem;
	fn blocks(&self) -> impl Iterator<Item = Block<'_>>;
}

impl Rows for ConstraintSystem {
	fn header(&self) -> &ConstraintSystem {
		self
	}

	fn blocks(&self) -> impl Iterator<Item = Block<'_>> {
		std::iter::once(Block {
			template: self,
			instances: 1,
			family: None,
		})
	}
}

impl Rows for Implicit {
	fn header(&self) -> &ConstraintSystem {
		&self.header
	}

	fn blocks(&self) -> impl Iterator<Item = Block<'_>> {
		self.families.iter().map(|family| Block {
			template: &family.template,
			instances: family.instances,
			family: Some(family),
		})
	}
}
