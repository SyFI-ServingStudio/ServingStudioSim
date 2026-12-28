//! The DSL's two macros.
//!
//! `#[program("stage{}.forward", stage.index)]` on a method makes its body a program. It expands to `dsl::begin_program(format!(…))`, the
//! body and `dsl::end_program()`, and returns the body's value. The arguments are those of `format!` and may use the method's parameters.
//!
//! `#[derive(Stash)]` generates `dsl::Stash::tensor_ids`: the `tensor_ids()` of every field, in declaration order. Field types must
//! implement `dsl::Stash` (`Tensor`, `Option<_>`, `Vec<_>` and other types that derive Stash). An enum expands per variant.

use proc_macro::TokenStream;
use quote::{format_ident, quote};
use syn::{parse_macro_input, Data, DeriveInput, Fields, ItemFn};

#[proc_macro_attribute]
pub fn program(arguments: TokenStream, item: TokenStream) -> TokenStream {
    let name_arguments = proc_macro2::TokenStream::from(arguments);
    let function = parse_macro_input!(item as ItemFn);
    let ItemFn { attrs, vis, sig, block } = function;
    let expanded = quote! {
        #(#attrs)*
        #vis #sig {
            crate::unison::dsl::begin_program(::std::format!(#name_arguments));
            let output = (move || #block)();
            crate::unison::dsl::end_program();
            output
        }
    };
    expanded.into()
}

#[proc_macro_derive(Stash)]
pub fn derive_stash(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    let name = &input.ident;
    let body = match &input.data {
        Data::Struct(data) => {
            let fields: Vec<_> = data.fields.iter().enumerate().map(|(index, field)| match &field.ident {
                Some(ident) => quote! { self.#ident },
                None => {
                    let index = syn::Index::from(index);
                    quote! { self.#index }
                }
            }).collect();
            quote! {
                let mut tensor_ids = ::std::vec::Vec::new();
                #( tensor_ids.extend(crate::unison::dsl::Stash::tensor_ids(&#fields)); )*
                tensor_ids
            }
        }
        Data::Enum(data) => {
            let arms = data.variants.iter().map(|variant| {
                let variant_name = &variant.ident;
                match &variant.fields {
                    Fields::Named(named) => {
                        let bindings: Vec<_> = named.named.iter().map(|field| field.ident.clone().unwrap()).collect();
                        quote! { #name::#variant_name { #(#bindings),* } => { #( tensor_ids.extend(crate::unison::dsl::Stash::tensor_ids(#bindings)); )* } }
                    }
                    Fields::Unnamed(unnamed) => {
                        let bindings: Vec<_> = (0..unnamed.unnamed.len()).map(|index| format_ident!("field{index}")).collect();
                        quote! { #name::#variant_name ( #(#bindings),* ) => { #( tensor_ids.extend(crate::unison::dsl::Stash::tensor_ids(#bindings)); )* } }
                    }
                    Fields::Unit => quote! { #name::#variant_name => {} },
                }
            });
            quote! {
                let mut tensor_ids = ::std::vec::Vec::new();
                match self { #(#arms)* }
                tensor_ids
            }
        }
        Data::Union(_) => {
            return syn::Error::new_spanned(name, "Stash 不能用在 union 上").to_compile_error().into();
        }
    };
    let (impl_generics, type_generics, where_clause) = input.generics.split_for_impl();
    quote! {
        impl #impl_generics crate::unison::dsl::Stash for #name #type_generics #where_clause {
            fn tensor_ids(&self) -> ::std::vec::Vec<crate::unison::dsl::Tensor> { #body }
        }
    }
    .into()
}
