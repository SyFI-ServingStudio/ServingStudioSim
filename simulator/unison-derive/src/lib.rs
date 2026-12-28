//! The DSL's two macros.
//!
//! `#[program("stage{}.forward", stage.index)]` on a method makes its body a program. It expands to `dsl::begin_program(format!(…))`, the
//! body and `dsl::end_program()`, and returns the body's value. The arguments are those of `format!` and may use the method's parameters.
//!
//! `#[derive(Stash)]` generates `dsl::Stash` field by field, in declaration order: `tensor_ids` lists every field's tensors, `select`
//! joins every field of two values as `{name}.{field}`. Field types must implement `dsl::Stash` (`Tensor`, `Option<_>`, `Vec<_>` and
//! other types that derive Stash). The only field of `Type(value)` or `Variant(value)` joins as `{name}`. An enum expands per variant;
//! `select` needs the same variant on both sides.

use proc_macro::TokenStream;
use quote::{format_ident, quote};
use syn::{parse_macro_input, Data, DeriveInput, Fields, Ident, ItemFn, Member};

#[proc_macro_attribute]
pub fn program(arguments: TokenStream, item: TokenStream) -> TokenStream {
    let name_arguments = proc_macro2::TokenStream::from(arguments);
    let function = parse_macro_input!(item as ItemFn);
    let ItemFn { attrs, vis, sig, block } = function;
    let expanded = quote! {
        #(#attrs)*
        #vis #sig {
            ::engine::unison::dsl::begin_program(::std::format!(#name_arguments));
            let output = (move || #block)();
            ::engine::unison::dsl::end_program();
            output
        }
    };
    expanded.into()
}

#[proc_macro_derive(Stash)]
pub fn derive_stash(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    let name = &input.ident;
    let (tensor_ids, select) = match &input.data {
        Data::Struct(data) => {
            let fields: Vec<_> = data.fields.iter().enumerate().map(|(index, field)| match &field.ident {
                Some(ident) => quote! { self.#ident },
                None => {
                    let index = syn::Index::from(index);
                    quote! { self.#index }
                }
            }).collect();
            let tensor_ids = quote! {
                let mut tensor_ids = ::std::vec::Vec::new();
                #( tensor_ids.extend(::engine::unison::dsl::Stash::tensor_ids(&#fields)); )*
                tensor_ids
            };
            let members: Vec<Member> = data.fields.members().collect();
            let joined = select_members(&members, |side, member| quote! { #side.#member });
            (tensor_ids, quote! { #name { #joined } })
        }
        Data::Enum(data) => {
            let arms = data.variants.iter().map(|variant| {
                let variant_name = &variant.ident;
                match &variant.fields {
                    Fields::Named(named) => {
                        let bindings: Vec<_> = named.named.iter().map(|field| field.ident.clone().unwrap()).collect();
                        quote! { #name::#variant_name { #(#bindings),* } => { #( tensor_ids.extend(::engine::unison::dsl::Stash::tensor_ids(#bindings)); )* } }
                    }
                    Fields::Unnamed(unnamed) => {
                        let bindings: Vec<_> = (0..unnamed.unnamed.len()).map(|index| format_ident!("field{index}")).collect();
                        quote! { #name::#variant_name ( #(#bindings),* ) => { #( tensor_ids.extend(::engine::unison::dsl::Stash::tensor_ids(#bindings)); )* } }
                    }
                    Fields::Unit => quote! { #name::#variant_name => {} },
                }
            });
            let tensor_ids = quote! {
                let mut tensor_ids = ::std::vec::Vec::new();
                match self { #(#arms)* }
                tensor_ids
            };
            let select_arms = data.variants.iter().map(|variant| {
                let variant_name = &variant.ident;
                let members: Vec<Member> = variant.fields.members().collect();
                let binding = |side: &str, member: &Member| match member {
                    Member::Named(field) => format_ident!("{side}_{field}"),
                    Member::Unnamed(index) => format_ident!("{side}_{}", index.index),
                };
                let bindings = |side: &str| members.iter().map(|member| binding(side, member)).collect::<Vec<_>>();
                let (true_bindings, false_bindings) = (bindings("when_true"), bindings("when_false"));
                let joined = select_members(&members, |side, member| {
                    let binding = binding(&side.to_string(), member);
                    quote! { #binding }
                });
                quote! {
                    (#name::#variant_name { #(#members: #true_bindings),* }, #name::#variant_name { #(#members: #false_bindings),* }) => #name::#variant_name { #joined },
                }
            });
            let select = quote! {
                #[allow(unreachable_patterns)]
                match (when_true, when_false) {
                    #(#select_arms)*
                    _ => ::std::panic!("{name}: the two branches return different variants of {}", ::std::stringify!(#name)),
                }
            };
            (tensor_ids, select)
        }
        Data::Union(_) => {
            return syn::Error::new_spanned(name, "Stash cannot be derived for a union").to_compile_error().into();
        }
    };
    let (impl_generics, type_generics, where_clause) = input.generics.split_for_impl();
    quote! {
        impl #impl_generics ::engine::unison::dsl::Stash for #name #type_generics #where_clause {
            fn tensor_ids(&self) -> ::std::vec::Vec<::engine::unison::dsl::Tensor> { #tensor_ids }
            #[allow(unused_variables)]
            fn select(predicate: &::engine::unison::batch::BatchPredicate, when_true: Self, when_false: Self, name: &str) -> Self { #select }
        }
    }
    .into()
}

/// `member: Stash::select(…)` for every member; `value` is how a side's member is read.
fn select_members(members: &[Member], value: impl Fn(&Ident, &Member) -> proc_macro2::TokenStream) -> proc_macro2::TokenStream {
    let joined = members.iter().map(|member| {
        let (when_true, when_false) = (value(&format_ident!("when_true"), member), value(&format_ident!("when_false"), member));
        let field = match member {
            Member::Named(field) => format!(".{field}"),
            Member::Unnamed(_) if members.len() == 1 => String::new(),
            Member::Unnamed(index) => format!(".{}", index.index),
        };
        quote! { #member: ::engine::unison::dsl::Stash::select(predicate, #when_true, #when_false, &::std::format!("{name}{}", #field)) }
    });
    quote! { #(#joined),* }
}
